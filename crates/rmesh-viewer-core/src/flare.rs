//! Flare gun: shoot light projectiles into the scene.
//!
//! Extracts a boundary surface mesh from dense tets (density ≥ threshold),
//! builds a BVH for fast ray-segment collision, and renders a debug overlay.

use glam::{Quat, Vec3};
use rmesh_interact::{Primitive, PrimitiveKind};
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
use std::sync::mpsc;

const GRAVITY: Vec3 = Vec3::new(0.0, 0.0, 9.81); // +Z is down in COLMAP coords (-Z up)
const INITIAL_SPEED: f32 = 15.0;
const TIME_SCALE: f32 = 0.1; // slow motion
const MAX_LIFETIME: f32 = 30.0;
const FADE_DURATION: f32 = 5.0;
const FLARE_COLOR: [f32; 3] = [1.0, 0.85, 0.5];
const FLARE_INTENSITY: f32 = 0.4;
const FLARE_RADIUS: f32 = 0.25;
/// The model is ~17 units tall along its local axis.
const FLARE_MODEL_HEIGHT: f32 = 17.0;
const FLARE_MODEL_SCALE: f32 = 2.0 * FLARE_RADIUS / FLARE_MODEL_HEIGHT;
/// Outer face of the glowing cap: source +Y becomes local -Z on import.
const FLARE_LIGHT_OFFSET: Vec3 = Vec3::new(0.0, 0.0, -8.842294 * FLARE_MODEL_SCALE);
/// Half-width of the body cylinder after scaling: the source body has
/// R ≈ 0.92 in the Y-up glTF, and `FLARE_MODEL_SCALE` carries it to ~0.027
/// in world units. Used to lift the model off angled walls on collision.
const FLARE_BODY_RADIUS: f32 = 0.92 * FLARE_MODEL_SCALE;

const BVH_MAX_LEAF: usize = 4;

// -----------------------------------------------------------------------
// Tet face winding — matches rmesh-util TET_FACES
// -----------------------------------------------------------------------

/// Tet face vertex indices: [a, b, c, opposite].
const TET_FACES: [[usize; 4]; 4] = [[0, 2, 1, 3], [1, 2, 3, 0], [0, 3, 2, 1], [3, 0, 1, 2]];

// -----------------------------------------------------------------------
// Collision Mesh: boundary surface from dense tets + BVH
// -----------------------------------------------------------------------

struct BvhNode {
    aabb_min: Vec3,
    aabb_max: Vec3,
    /// Leaf: start index into `tri_order`. Internal: left child node index.
    first: u32,
    /// Leaf: triangle count (>0). Internal: right child node index (first field is left).
    count_or_right: u32,
}

impl BvhNode {
    fn is_leaf(&self) -> bool {
        // We ensure internal nodes always have count_or_right set to a node index
        // and leaves always have count > 0. We use a sentinel: internal nodes are
        // flagged by having the high bit set on count_or_right.
        self.count_or_right & (1 << 31) == 0
    }
}

/// Unpack a `(tet_id << 2) | face_idx` face id into its two components.
#[inline]
pub fn unpack_face(packed: u32) -> (usize, usize) {
    ((packed >> 2) as usize, (packed & 3) as usize)
}

/// Boundary faces of the density-thresholded region, packed as
/// `(tet_id << 2) | face_idx` — the same convention
/// [`rmesh_raytrace::build_boundary_bvh`] uses.
///
/// A face is on the boundary when exactly one tet passing `threshold` claims
/// it, so faces shared by two dense tets (interior) drop out while faces on the
/// domain boundary are kept. The result is therefore a closed surface, which is
/// what makes its back faces a usable "ray exits the solid here" bound.
/// Per-tet opacity: the alpha a single tet contributes to a ray that crosses it.
///
/// Thresholding raw density is the wrong test for "is this solid". Opacity is
/// `1 - exp(-density * dt)`, so a large sparse tet can block more light than a
/// small dense one, and a density-only threshold both admits tets that are
/// nearly transparent and rejects tets that are not. `project_compute.wgsl`
/// already makes this distinction for its own cull (`density * longest_edge`).
///
/// `dt` here is the mean chord `4V/S` — the average length of a ray's path
/// through a convex body — rather than the longest edge, because the question is
/// what a typical ray sees, not the worst case. Measured on `stump_conserv` the
/// mean per-fragment alpha is 0.114, so the typical tet is nowhere near opaque
/// on its own and the distinction matters.
///
/// The result is in [0, 1] and means the same thing in every scene, which is
/// what makes a shared default threshold possible at all.
pub fn tet_alphas(verts: &[f32], idxs: &[u32], densities: &[f32], tet_count: usize) -> Vec<f32> {
    #[cfg(not(target_arch = "wasm32"))]
    use rayon::prelude::*;
    #[cfg(not(target_arch = "wasm32"))]
    let iter = (0..tet_count).into_par_iter();
    #[cfg(target_arch = "wasm32")]
    let iter = 0..tet_count;
    iter
        .map(|t| {
            let p = |k: usize| v3_from(verts, idxs[t * 4 + k] as usize);
            let (a, b, c, d) = (p(0), p(1), p(2), p(3));
            let (e1, e2, e3) = (b - a, c - a, d - a);
            let vol = e1.cross(e2).dot(e3).abs() / 6.0;
            // Four faces of the tet, each half the cross product of two edges.
            let area = 0.5
                * (e1.cross(e2).length()
                    + e1.cross(e3).length()
                    + e2.cross(e3).length()
                    + (c - b).cross(d - b).length());
            if area <= 1e-20 {
                return 0.0;
            }
            let dt = 4.0 * vol / area;
            1.0 - (-densities[t] * dt).exp()
        })
        .collect()
}

/// Boundary faces of the dense set, given a prebuilt tet adjacency.
///
/// The adjacency (`neighbors[tet * 4 + face]` = the tet across that face, or -1)
/// depends only on the tetrahedralization, so it survives every threshold and
/// erosion change and is worth building once and keeping. With it in hand both
/// erosion and extraction become linear scans over `dense`, which is what makes
/// the threshold slider usable — the hashing variant below is seconds per move
/// on a multi-million-tet scene.
///
/// Face `f` of a dense tet is on the boundary exactly when the tet across it is
/// absent or not dense. Output is ascending in packed id by construction, so it
/// needs no sort to be reproducible.
/// `metric` is a per-tet solidity score, not necessarily density: the shell
/// passes [`tet_alphas`], the collision mesh passes raw densities.
pub fn extract_boundary_faces_adj(
    neighbors: &[i32],
    metric: &[f32],
    tet_count: usize,
    threshold: f32,
    erosion_steps: u32,
) -> Vec<u32> {
    let mut dense: Vec<bool> = (0..tet_count).map(|t| metric[t] >= threshold).collect();
    let initial_dense = dense.iter().filter(|&&d| d).count();

    // A tet owns a boundary face exactly when it is in the outer layer, so
    // peeling every tet that owns one is one erosion step. Collect first, then
    // apply — peeling in place would erode the whole set in a single sweep.
    let mut peel: Vec<u32> = Vec::new();
    for _ in 0..erosion_steps {
        peel.clear();
        for t in 0..tet_count {
            if !dense[t] {
                continue;
            }
            let on_boundary = neighbors[t * 4..t * 4 + 4]
                .iter()
                .any(|&n| n < 0 || !dense[n as usize]);
            if on_boundary {
                peel.push(t as u32);
            }
        }
        if peel.is_empty() {
            break;
        }
        for &t in &peel {
            dense[t as usize] = false;
        }
    }

    let mut faces = Vec::new();
    for t in 0..tet_count {
        if !dense[t] {
            continue;
        }
        for f in 0..4usize {
            let n = neighbors[t * 4 + f];
            if n < 0 || !dense[n as usize] {
                faces.push(((t as u32) << 2) | f as u32);
            }
        }
    }

    // The two fractions say whether the threshold found a solid at all: a set
    // that survives erosion roughly intact is a blob worth surfacing, while one
    // that collapses was a scatter of thin sheets that never had an interior.
    let surviving = dense.iter().filter(|&&d| d).count();
    log::info!(
        "[shell] dense {}/{} ({:.2}%) -> after erosion {} ({:.2}%), {} boundary faces",
        initial_dense,
        tet_count,
        100.0 * initial_dense as f64 / tet_count.max(1) as f64,
        surviving,
        100.0 * surviving as f64 / tet_count.max(1) as f64,
        faces.len(),
    );

    faces
}

pub fn extract_boundary_faces(
    idxs: &[u32],
    densities: &[f32],
    tet_count: usize,
    threshold: f32,
    erosion_steps: u32,
) -> Vec<u32> {
    // Builds the adjacency and throws it away. Fine for a one-shot caller such
    // as the collision mesh; anything that re-extracts as a setting moves should
    // hold the adjacency and call `extract_boundary_faces_adj` directly, which
    // is what `ShellSystem` does.
    let neighbors = rmesh_raytrace::compute_tet_neighbors(idxs, tet_count);
    extract_boundary_faces_adj(&neighbors, densities, tet_count, threshold, erosion_steps)
}

pub struct CollisionMesh {
    /// Boundary triangles: [v0, v1, v2] per triangle.
    triangles: Vec<[Vec3; 3]>,
    /// Per-triangle outward normal.
    normals: Vec<Vec3>,
    /// BVH nodes (flat array).
    bvh: Vec<BvhNode>,
    /// Triangle indices ordered by BVH traversal.
    tri_order: Vec<u32>,
}

impl CollisionMesh {
    /// Extract the boundary surface of the dense region and build a BVH.
    pub fn build(scene_data: &rmesh_data::SceneData, threshold: f32) -> Self {
        Self::build_from_slices(
            &scene_data.vertices,
            &scene_data.indices,
            &scene_data.densities,
            scene_data.tet_count as usize,
            threshold,
        )
    }

    /// Extract the boundary surface of the dense region and build a BVH,
    /// reusing a precomputed tet adjacency.
    pub fn build_with_adj(
        scene_data: &rmesh_data::SceneData,
        neighbors: &[i32],
        threshold: f32,
    ) -> Self {
        let boundary = extract_boundary_faces_adj(
            neighbors,
            &scene_data.densities,
            scene_data.tet_count as usize,
            threshold,
            0,
        );
        Self::from_boundary(&scene_data.vertices, &scene_data.indices, &boundary, threshold)
    }

    /// Same as [`build`] but thresholds per-tet optical opacity (`tet_alphas`, in `[0, 1]`)
    /// with optional morphological erosion, ignoring wispy air-halo tets above visible surfaces.
    pub fn build_alpha(
        scene_data: &rmesh_data::SceneData,
        alpha_threshold: f32,
        erosion_steps: u32,
    ) -> Self {
        let alphas = tet_alphas(
            &scene_data.vertices,
            &scene_data.indices,
            &scene_data.densities,
            scene_data.tet_count as usize,
        );
        let boundary = extract_boundary_faces(
            &scene_data.indices,
            &alphas,
            scene_data.tet_count as usize,
            alpha_threshold,
            erosion_steps,
        );
        Self::from_boundary(
            &scene_data.vertices,
            &scene_data.indices,
            &boundary,
            alpha_threshold,
        )
    }

    /// Same as [`build_alpha`] reusing precomputed tet adjacency.
    pub fn build_alpha_with_adj(
        scene_data: &rmesh_data::SceneData,
        neighbors: &[i32],
        alpha_threshold: f32,
        erosion_steps: u32,
    ) -> Self {
        let alphas = tet_alphas(
            &scene_data.vertices,
            &scene_data.indices,
            &scene_data.densities,
            scene_data.tet_count as usize,
        );
        let boundary = extract_boundary_faces_adj(
            neighbors,
            &alphas,
            scene_data.tet_count as usize,
            alpha_threshold,
            erosion_steps,
        );
        Self::from_boundary(
            &scene_data.vertices,
            &scene_data.indices,
            &boundary,
            alpha_threshold,
        )
    }

    /// Same as [`build`] but takes the raw slices directly — used by the
    /// async background rebuild path which moves owned `Vec`s into a thread.
    pub fn build_from_slices(
        verts: &[f32],
        idxs: &[u32],
        densities: &[f32],
        tet_count: usize,
        threshold: f32,
    ) -> Self {
        let boundary = extract_boundary_faces(idxs, densities, tet_count, threshold, 0);
        Self::from_boundary(verts, idxs, &boundary, threshold)
    }

    fn from_boundary(verts: &[f32], idxs: &[u32], boundary: &[u32], threshold: f32) -> Self {

        let mut triangles = Vec::with_capacity(boundary.len());
        let mut normals = Vec::with_capacity(boundary.len());

        for &packed in boundary {
            let (t, fi) = unpack_face(packed);
            let ti = [
                idxs[t * 4],
                idxs[t * 4 + 1],
                idxs[t * 4 + 2],
                idxs[t * 4 + 3],
            ];
            let face = &TET_FACES[fi];

            let v0 = v3_from(verts, ti[face[0]] as usize);
            let v1 = v3_from(verts, ti[face[1]] as usize);
            let v2 = v3_from(verts, ti[face[2]] as usize);

            let normal = (v1 - v0).cross(v2 - v0);
            let len = normal.length();
            if len < 1e-12 {
                continue; // degenerate face
            }

            // Orient outward: normal should point away from the opposite vertex
            let opp = v3_from(verts, ti[face[3]] as usize);
            let center = (v0 + v1 + v2) / 3.0;
            let outward = if normal.dot(center - opp) >= 0.0 {
                normal / len
            } else {
                -normal / len
            };

            triangles.push([v0, v1, v2]);
            normals.push(outward);
        }

        log::info!(
            "Collision mesh: {} boundary triangles from {} dense-tet boundary faces (threshold={:.3})",
            triangles.len(),
            boundary.len(),
            threshold,
        );

        // Build BVH
        let (bvh, tri_order) = build_bvh(&triangles);

        Self {
            triangles,
            normals,
            bvh,
            tri_order,
        }
    }

    /// Ray-segment intersection. Returns the closest hit distance t ∈ (0, t_max], or None.
    #[allow(dead_code)] // exercised by tests; kept on the public API
    pub fn ray_intersect(&self, origin: Vec3, dir: Vec3, t_max: f32) -> Option<f32> {
        self.ray_intersect_with_normal(origin, dir, t_max)
            .map(|(t, _)| t)
    }

    /// Like [`ray_intersect`] but also returns the outward surface normal of the hit triangle.
    pub fn ray_intersect_with_normal(
        &self,
        origin: Vec3,
        dir: Vec3,
        t_max: f32,
    ) -> Option<(f32, Vec3)> {
        if self.bvh.is_empty() {
            return None;
        }

        let inv_dir = Vec3::new(
            if dir.x.abs() > 1e-20 {
                1.0 / dir.x
            } else {
                f32::copysign(1e20, dir.x)
            },
            if dir.y.abs() > 1e-20 {
                1.0 / dir.y
            } else {
                f32::copysign(1e20, dir.y)
            },
            if dir.z.abs() > 1e-20 {
                1.0 / dir.z
            } else {
                f32::copysign(1e20, dir.z)
            },
        );

        let mut closest = t_max;
        let mut hit_tri: Option<usize> = None;
        let mut stack = [0u32; 64];
        stack[0] = 0;
        let mut sp = 1;

        while sp > 0 {
            sp -= 1;
            let node_idx = stack[sp] as usize;
            let node = &self.bvh[node_idx];

            if !ray_aabb(origin, inv_dir, node.aabb_min, node.aabb_max, closest) {
                continue;
            }

            if node.is_leaf() {
                let start = node.first as usize;
                let count = node.count_or_right as usize;
                for i in start..start + count {
                    let ti = self.tri_order[i] as usize;
                    let [v0, v1, v2] = self.triangles[ti];
                    if let Some(t) = ray_triangle(origin, dir, v0, v1, v2) {
                        if t > 0.0 && t <= closest {
                            closest = t;
                            hit_tri = Some(ti);
                        }
                    }
                }
            } else {
                let left = node.first;
                let right = node.count_or_right & !(1 << 31);
                if sp + 2 <= stack.len() {
                    stack[sp] = left;
                    sp += 1;
                    stack[sp] = right;
                    sp += 1;
                }
            }
        }

        hit_tri.map(|ti| (closest, self.normals[ti]))
    }

    /// Convert to PrimitiveVertex triangles for debug visualization.
    pub fn to_debug_vertices(&self) -> Vec<rmesh_compositor::PrimitiveVertex> {
        let mut out = Vec::with_capacity(self.triangles.len() * 3);
        for (i, &[v0, v1, v2]) in self.triangles.iter().enumerate() {
            let n = self.normals[i];
            for v in [v0, v1, v2] {
                out.push(rmesh_compositor::PrimitiveVertex {
                    position: v.to_array(),
                    normal: n.to_array(),
                    uv: [0.0, 0.0],
                    tangent: [1.0, 0.0, 0.0, 1.0],
                });
            }
        }
        out
    }

    pub fn triangle_count(&self) -> usize {
        self.triangles.len()
    }

    /// World-space bounding box of the collision mesh, or `None` if empty.
    pub fn bounds(&self) -> Option<(Vec3, Vec3)> {
        self.bvh.first().map(|root| (root.aabb_min, root.aabb_max))
    }

    /// Probe downward along `+Z` (COLMAP gravity) from `pos.z - max_up` to `pos.z + max_down`
    /// to find the highest walkable floor surface (`|normal.z| >= min_up_dot`).
    /// Returns `(ground_z, upward_normal)` where `upward_normal.z <= 0`.
    pub fn ground_probe(
        &self,
        pos: Vec3,
        max_up: f32,
        max_down: f32,
        min_up_dot: f32,
    ) -> Option<(f32, Vec3)> {
        if self.bvh.is_empty() {
            return None;
        }
        let origin = Vec3::new(pos.x, pos.y, pos.z - max_up);
        let dir = Vec3::Z;
        let max_t = (max_up + max_down).max(1e-4);
        let inv_dir = Vec3::new(1e20, 1e20, 1.0);

        let mut best_dist = f32::INFINITY;
        let mut hit: Option<(f32, Vec3)> = None;
        let mut stack = [0u32; 64];
        stack[0] = 0;
        let mut sp = 1;

        while sp > 0 {
            sp -= 1;
            let node = &self.bvh[stack[sp] as usize];
            if !ray_aabb(origin, inv_dir, node.aabb_min, node.aabb_max, max_t) {
                continue;
            }
            if node.is_leaf() {
                let start = node.first as usize;
                let count = node.count_or_right as usize;
                for i in start..start + count {
                    let ti = self.tri_order[i] as usize;
                    let n = self.normals[ti];
                    // Only accept upward-facing floor surfaces (COLMAP -Z up => outward n.z < 0)
                    // so we never snap onto the underside/ceiling of overhead foliage or floaters.
                    if n.z > -min_up_dot {
                        continue;
                    }
                    let [v0, v1, v2] = self.triangles[ti];
                    if let Some(t) = ray_triangle(origin, dir, v0, v1, v2) {
                        if t > 0.0 && t <= max_t {
                            let hit_z = origin.z + t;
                            // Prefer the walkable surface closest to the query Z (with a slight
                            // penalty for stepping up) so overhead floater tets never ratchet
                            // a walking character upward.
                            let dz = hit_z - pos.z;
                            let score = if dz < 0.0 { -dz * 1.6 } else { dz };
                            if score < best_dist {
                                best_dist = score;
                                hit = Some((hit_z, n));
                            }
                        }
                    }
                }
            } else {
                let left = node.first;
                let right = node.count_or_right & !(1 << 31);
                if sp + 2 <= stack.len() {
                    stack[sp] = left;
                    sp += 1;
                    stack[sp] = right;
                    sp += 1;
                }
            }
        }

        hit
    }

    /// Test whether the open segment `(a, b)` is occluded by the collision mesh
    /// (with `margin` trimmed from each endpoint to avoid self-intersection).
    pub fn segment_occluded(&self, a: Vec3, b: Vec3, margin: f32) -> bool {
        let delta = b - a;
        let dist = delta.length();
        if dist <= 2.0 * margin + 1e-5 {
            return false;
        }
        let dir = delta / dist;
        self.ray_intersect(a + dir * margin, dir, dist - 2.0 * margin)
            .is_some()
    }

    /// Iteratively push a sphere `(center, radius)` out of overlapping collision triangles.
    /// Returns `(resolved_center, accumulated_push_normal)`.
    pub fn sphere_depentrate(&self, mut center: Vec3, radius: f32) -> (Vec3, Vec3) {
        if self.bvh.is_empty() || radius <= 0.0 {
            return (center, Vec3::ZERO);
        }
        let r_sq = radius * radius;
        let mut total_push = Vec3::ZERO;
        let mut stack = [0u32; 64];

        for _ in 0..3 {
            let mut moved = false;
            let bmin = center - Vec3::splat(radius);
            let bmax = center + Vec3::splat(radius);
            stack[0] = 0;
            let mut sp = 1;

            while sp > 0 {
                sp -= 1;
                let node = &self.bvh[stack[sp] as usize];
                if node.aabb_max.x < bmin.x
                    || node.aabb_min.x > bmax.x
                    || node.aabb_max.y < bmin.y
                    || node.aabb_min.y > bmax.y
                    || node.aabb_max.z < bmin.z
                    || node.aabb_min.z > bmax.z
                {
                    continue;
                }
                if node.is_leaf() {
                    let start = node.first as usize;
                    let count = node.count_or_right as usize;
                    for i in start..start + count {
                        let ti = self.tri_order[i] as usize;
                        let [v0, v1, v2] = self.triangles[ti];
                        let closest = closest_point_on_triangle(center, v0, v1, v2);
                        let diff = center - closest;
                        let d_sq = diff.length_squared();
                        if d_sq < r_sq && d_sq > 1e-12 {
                            let d = d_sq.sqrt();
                            let n = diff / d;
                            let push = n * (radius - d);
                            center += push;
                            total_push += push;
                            moved = true;
                        }
                    }
                } else {
                    let left = node.first;
                    let right = node.count_or_right & !(1 << 31);
                    if sp + 2 <= stack.len() {
                        stack[sp] = left;
                        sp += 1;
                        stack[sp] = right;
                        sp += 1;
                    }
                }
            }
            if !moved {
                break;
            }
        }
        (center, total_push)
    }
}

/// Closest point on triangle `(a, b, c)` to query point `p` (Ericson, Real-Time Collision Detection).
fn closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return a + ab * v;
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return a + ac * w;
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + (c - b) * w;
    }
    let denom = 1.0 / (va + vb + vc).max(1e-12);
    let v = vb * denom;
    let w = vc * denom;
    a + ab * v + ac * w
}

fn v3_from(verts: &[f32], vi: usize) -> Vec3 {
    Vec3::new(verts[vi * 3], verts[vi * 3 + 1], verts[vi * 3 + 2])
}

// -----------------------------------------------------------------------
// BVH construction
// -----------------------------------------------------------------------

fn build_bvh(triangles: &[[Vec3; 3]]) -> (Vec<BvhNode>, Vec<u32>) {
    let n = triangles.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }

    // Compute centroids and AABBs per triangle
    let mut centroids: Vec<Vec3> = Vec::with_capacity(n);
    let mut tri_mins: Vec<Vec3> = Vec::with_capacity(n);
    let mut tri_maxs: Vec<Vec3> = Vec::with_capacity(n);
    for &[v0, v1, v2] in triangles {
        centroids.push((v0 + v1 + v2) / 3.0);
        tri_mins.push(v0.min(v1).min(v2));
        tri_maxs.push(v0.max(v1).max(v2));
    }

    let mut tri_order: Vec<u32> = (0..n as u32).collect();
    let mut nodes: Vec<BvhNode> = Vec::new();

    build_bvh_recursive(
        &mut nodes,
        &mut tri_order,
        &centroids,
        &tri_mins,
        &tri_maxs,
        0,
        n,
    );

    (nodes, tri_order)
}

fn build_bvh_recursive(
    nodes: &mut Vec<BvhNode>,
    tri_order: &mut [u32],
    centroids: &[Vec3],
    tri_mins: &[Vec3],
    tri_maxs: &[Vec3],
    start: usize,
    end: usize,
) -> u32 {
    let count = end - start;

    // Compute AABB of this range
    let mut aabb_min = Vec3::splat(f32::INFINITY);
    let mut aabb_max = Vec3::splat(f32::NEG_INFINITY);
    for i in start..end {
        let ti = tri_order[i] as usize;
        aabb_min = aabb_min.min(tri_mins[ti]);
        aabb_max = aabb_max.max(tri_maxs[ti]);
    }

    // Leaf
    if count <= BVH_MAX_LEAF {
        let node_idx = nodes.len() as u32;
        nodes.push(BvhNode {
            aabb_min,
            aabb_max,
            first: start as u32,
            count_or_right: count as u32, // high bit clear → leaf
        });
        return node_idx;
    }

    // Find longest axis of centroid extent
    let mut cmin = Vec3::splat(f32::INFINITY);
    let mut cmax = Vec3::splat(f32::NEG_INFINITY);
    for i in start..end {
        let ti = tri_order[i] as usize;
        cmin = cmin.min(centroids[ti]);
        cmax = cmax.max(centroids[ti]);
    }
    let extent = cmax - cmin;
    let axis = if extent.x >= extent.y && extent.x >= extent.z {
        0
    } else if extent.y >= extent.z {
        1
    } else {
        2
    };

    // Sort by centroid along chosen axis, split at median
    let mid = start + count / 2;
    tri_order[start..end].select_nth_unstable_by(mid - start, |&a, &b| {
        let ca = centroids[a as usize][axis];
        let cb = centroids[b as usize][axis];
        ca.partial_cmp(&cb).unwrap_or(std::cmp::Ordering::Equal)
    });

    // Allocate this node (placeholder, will fill children after recursion)
    let node_idx = nodes.len() as u32;
    nodes.push(BvhNode {
        aabb_min,
        aabb_max,
        first: 0,
        count_or_right: 0,
    });

    let left = build_bvh_recursive(nodes, tri_order, centroids, tri_mins, tri_maxs, start, mid);
    let right = build_bvh_recursive(nodes, tri_order, centroids, tri_mins, tri_maxs, mid, end);

    // Fill in internal node: left child, right child with high bit set
    nodes[node_idx as usize].first = left;
    nodes[node_idx as usize].count_or_right = right | (1 << 31);

    node_idx
}

// -----------------------------------------------------------------------
// Ray intersection primitives
// -----------------------------------------------------------------------

/// Ray-AABB slab intersection test. Returns true if ray hits the box within [0, t_max].
fn ray_aabb(origin: Vec3, inv_dir: Vec3, aabb_min: Vec3, aabb_max: Vec3, t_max: f32) -> bool {
    let t1 = (aabb_min - origin) * inv_dir;
    let t2 = (aabb_max - origin) * inv_dir;
    let tmin = t1.min(t2);
    let tmax = t1.max(t2);
    let t_enter = tmin.x.max(tmin.y).max(tmin.z).max(0.0);
    let t_exit = tmax.x.min(tmax.y).min(tmax.z).min(t_max);
    t_enter <= t_exit
}

/// Möller-Trumbore ray-triangle intersection. Returns t if hit.
fn ray_triangle(origin: Vec3, dir: Vec3, v0: Vec3, v1: Vec3, v2: Vec3) -> Option<f32> {
    let e1 = v1 - v0;
    let e2 = v2 - v0;
    let h = dir.cross(e2);
    let a = e1.dot(h);
    if a.abs() < 1e-10 {
        return None;
    }
    let f = 1.0 / a;
    let s = origin - v0;
    let u = f * s.dot(h);
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = f * dir.dot(q);
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = f * e2.dot(q);
    if t > 1e-6 {
        Some(t)
    } else {
        None
    }
}

// -----------------------------------------------------------------------
// Flare
// -----------------------------------------------------------------------

struct Flare {
    position: Vec3,
    velocity: Vec3,
    /// Normalized velocity direction (preserved when stuck, for model orientation).
    last_dir: Vec3,
    lifetime: f32,
    stuck: bool,
    base_intensity: f32,
    /// Indices into the App's primitives vec (one per mesh in the model).
    primitive_indices: Vec<usize>,
}

// -----------------------------------------------------------------------
// FlareSystem
// -----------------------------------------------------------------------

pub struct FlareSystem {
    flares: Vec<Flare>,
    pub intensity: f32,
    pub density_threshold: f32,
    pub show_collision_mesh: bool,
    collision_mesh: Option<CollisionMesh>,
    walk_collision_mesh: Option<CollisionMesh>,
    last_built_threshold: f32,
    pub collision_mesh_dirty: bool,
    /// Number of custom meshes that belong to the flare model.
    pub flare_mesh_count: usize,
    /// Base custom mesh index for the flare model meshes.
    pub flare_mesh_base: usize,
    /// True when a flare model has been loaded.
    pub has_flare_model: bool,
    /// Material indices for each mesh in the flare model.
    pub flare_material_indices: Vec<usize>,
    /// In-flight async collision-mesh rebuild kicked off from
    /// [`start_async_rebuild`]. Polled each frame via [`poll_rebuild`].
    /// At most one pending rebuild — a fresh `start_async_rebuild` just
    /// drops the older receiver (its result will land and be ignored).
    pending_collision_rebuild: Option<mpsc::Receiver<CollisionMesh>>,
    /// Threshold used for the in-flight rebuild — only install the result
    /// if it still matches the current `density_threshold`.
    pending_collision_threshold: f32,
}

impl Default for FlareSystem {
    fn default() -> Self {
        Self {
            flares: Vec::new(),
            intensity: FLARE_INTENSITY,
            density_threshold: 0.05,
            show_collision_mesh: false,
            collision_mesh: None,
            walk_collision_mesh: None,
            last_built_threshold: -1.0,
            collision_mesh_dirty: false,
            flare_mesh_count: 0,
            flare_mesh_base: 0,
            has_flare_model: false,
            flare_material_indices: Vec::new(),
            pending_collision_rebuild: None,
            pending_collision_threshold: 0.0,
        }
    }
}

impl FlareSystem {
    pub fn shoot(
        &mut self,
        camera_pos: Vec3,
        camera_forward: Vec3,
        primitives: &mut Vec<Primitive>,
        next_id: &mut u32,
    ) {
        let flare_id = *next_id;
        *next_id += 1;

        let mesh_count = if self.has_flare_model {
            self.flare_mesh_count.max(1)
        } else {
            1
        };
        let mut indices = Vec::with_capacity(mesh_count);

        let base_intensity = self.intensity.max(0.0);
        for mesh_i in 0..mesh_count {
            let name = format!("Flare.{:03}.{}", flare_id, mesh_i);
            let kind = if self.has_flare_model {
                PrimitiveKind::CustomMesh(self.flare_mesh_base + mesh_i)
            } else {
                PrimitiveKind::PointLight
            };

            let mut prim = Primitive::new(kind, name);
            prim.transform.position = camera_pos;
            prim.transform.scale = Vec3::splat(FLARE_MODEL_SCALE);
            prim.transform.rotation = dir_to_rotation(camera_forward);
            prim.color = Some([
                FLARE_COLOR[0],
                FLARE_COLOR[1],
                FLARE_COLOR[2],
                base_intensity,
            ]);

            if mesh_i < self.flare_material_indices.len() {
                prim.material_index = Some(self.flare_material_indices[mesh_i]);
            }

            indices.push(primitives.len());
            primitives.push(prim);
        }

        // The model meshes are visual geometry; the baker consumes explicit
        // lights. Track this light with the same lifetime/physics as the model.
        if self.has_flare_model {
            let mut light = Primitive::new(
                PrimitiveKind::PointLight,
                format!("Flare.{:03}.Light", flare_id),
            );
            light.transform.position = camera_pos + dir_to_rotation(camera_forward) * FLARE_LIGHT_OFFSET;
            light.transform.scale = Vec3::splat(FLARE_MODEL_SCALE);
            light.color = Some([
                FLARE_COLOR[0],
                FLARE_COLOR[1],
                FLARE_COLOR[2],
                base_intensity,
            ]);
            indices.push(primitives.len());
            primitives.push(light);
        }

        self.flares.push(Flare {
            position: camera_pos,
            velocity: camera_forward * INITIAL_SPEED,
            last_dir: camera_forward,
            lifetime: MAX_LIFETIME,
            stuck: false,
            base_intensity,
            primitive_indices: indices,
        });
    }

    /// Force-rebuild the collision mesh from the given scene. Call this right
    /// after a new scene is loaded so the BVH is cached up front, avoiding a
    /// hitch the first time a flare is fired or the collision mesh is shown.
    /// Also clears the stale mesh left over from a previously loaded scene.
    pub fn rebuild_collision_mesh(&mut self, scene_data: &rmesh_data::SceneData) {
        self.collision_mesh = None;
        self.walk_collision_mesh = None;
        self.last_built_threshold = -1.0;
        self.ensure_collision_mesh(scene_data);
    }

    /// Same as [`rebuild_collision_mesh`], reusing a precomputed tet adjacency
    /// so startup does not rebuild the adjacency map twice.
    pub fn rebuild_collision_mesh_with_adj(
        &mut self,
        scene_data: &rmesh_data::SceneData,
        neighbors: &[i32],
    ) {
        self.collision_mesh = Some(CollisionMesh::build_with_adj(
            scene_data,
            neighbors,
            self.density_threshold,
        ));
        self.last_built_threshold = self.density_threshold;
    }

    /// Kick off a background BVH rebuild from the current scene data. Returns
    /// immediately — the new mesh installs once [`poll_rebuild`] sees the
    /// result. Replaces any in-flight rebuild; the old result is dropped.
    /// Used after a PBD soft-body grab confirm so flares track the deformed
    /// surface without blocking the user.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn start_async_rebuild(&mut self, scene_data: &rmesh_data::SceneData) {
        if scene_data.tet_count == 0 {
            return;
        }
        let verts = scene_data.vertices.clone();
        let idxs = scene_data.indices.clone();
        let densities = scene_data.densities.clone();
        let tet_count = scene_data.tet_count as usize;
        let threshold = self.density_threshold;
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let t0 = std::time::Instant::now();
            let mesh =
                CollisionMesh::build_from_slices(&verts, &idxs, &densities, tet_count, threshold);
            log::info!(
                "[flare] async collision-mesh rebuild done in {:.2}s",
                t0.elapsed().as_secs_f64()
            );
            // Receiver may be gone if a newer rebuild superseded us — that's fine.
            let _ = tx.send(mesh);
        });
        self.pending_collision_rebuild = Some(rx);
        self.pending_collision_threshold = threshold;
    }

    /// Try to install any completed async rebuild. Cheap (non-blocking
    /// `try_recv`); safe to call every frame.
    pub fn poll_rebuild(&mut self) {
        let Some(rx) = self.pending_collision_rebuild.as_ref() else {
            return;
        };
        match rx.try_recv() {
            Ok(mesh) => {
                // Only install if the threshold hasn't changed under us; if it
                // has, ensure_collision_mesh will rebuild synchronously anyway.
                if (self.pending_collision_threshold - self.density_threshold).abs() < 1e-6 {
                    self.collision_mesh = Some(mesh);
                    self.last_built_threshold = self.pending_collision_threshold;
                    self.collision_mesh_dirty = true;
                }
                self.pending_collision_rebuild = None;
            }
            Err(mpsc::TryRecvError::Empty) => {} // still building
            Err(mpsc::TryRecvError::Disconnected) => {
                // Thread panicked — drop the receiver, no install.
                self.pending_collision_rebuild = None;
            }
        }
    }

    /// Rebuild the collision mesh if the threshold changed or it hasn't been built yet.
    pub fn invalidate_geometry(&mut self) {
        self.collision_mesh = None;
        self.walk_collision_mesh = None;
        self.collision_mesh_dirty = true;
    }

    pub fn ensure_collision_mesh(&mut self, scene_data: &rmesh_data::SceneData) {
        if scene_data.tet_count == 0 {
            return;
        }
        if self.collision_mesh.is_some()
            && (self.last_built_threshold - self.density_threshold).abs() < 1e-6
        {
            return;
        }
        self.collision_mesh = Some(CollisionMesh::build(scene_data, self.density_threshold));
        self.last_built_threshold = self.density_threshold;
        self.collision_mesh_dirty = true;
    }

    pub fn tick(
        &mut self,
        dt: f32,
        primitives: &mut Vec<Primitive>,
        scene_data: &rmesh_data::SceneData,
    ) {
        if self.flares.is_empty() || dt <= 0.0 {
            return;
        }

        let dt = dt * TIME_SCALE;

        // Ensure collision mesh exists
        self.ensure_collision_mesh(scene_data);

        for flare in &mut self.flares {
            if !flare.stuck {
                let new_vel = flare.velocity + GRAVITY * dt;
                let new_pos = flare.position + new_vel * dt;

                // Track direction for model orientation
                if new_vel.length_squared() > 1e-8 {
                    flare.last_dir = new_vel.normalize();
                }

                // Ray-segment collision: test from old position toward new position
                let segment = new_pos - flare.position;
                let seg_len = segment.length();

                let hit = if seg_len > 1e-8 {
                    let dir = segment / seg_len;
                    self.collision_mesh.as_ref().and_then(|mesh| {
                        mesh.ray_intersect_with_normal(flare.position, dir, seg_len)
                    })
                } else {
                    None
                };

                if let Some((t, normal)) = hit {
                    let dir = segment / seg_len;
                    // Back the center off along the velocity so the leading
                    // end of the model is at the hit point, then push it
                    // outward along the surface normal by the model's lateral
                    // radius so the cylinder body doesn't clip into angled
                    // walls (purely-perpendicular hits get a negligible lift).
                    flare.position +=
                        dir * (t - FLARE_RADIUS).max(0.0) + normal * FLARE_BODY_RADIUS;
                    flare.velocity = Vec3::ZERO;
                    flare.stuck = true;
                } else {
                    flare.position = new_pos;
                    flare.velocity = new_vel;
                }
            }

            // Decay lifetime
            flare.lifetime -= dt;

            // Update all primitive transforms and fade intensity
            let fade = if flare.lifetime < FADE_DURATION {
                (flare.lifetime / FADE_DURATION).max(0.0)
            } else {
                1.0
            };
            let intensity = flare.base_intensity * fade;
            let rotation = dir_to_rotation(flare.last_dir);

            for &prim_idx in &flare.primitive_indices {
                if let Some(prim) = primitives.get_mut(prim_idx) {
                    prim.transform.position = flare.position
                        + if self.has_flare_model && prim.kind == PrimitiveKind::PointLight {
                            rotation * FLARE_LIGHT_OFFSET
                        } else {
                            Vec3::ZERO
                        };
                    prim.transform.rotation = rotation;
                    prim.color = Some([FLARE_COLOR[0], FLARE_COLOR[1], FLARE_COLOR[2], intensity]);
                }
            }
        }

        // Remove expired flares and their primitives.
        let mut to_remove: Vec<usize> = Vec::new();
        for (i, flare) in self.flares.iter().enumerate() {
            if flare.lifetime <= 0.0 {
                to_remove.push(i);
            }
        }

        to_remove.sort_unstable();
        for &flare_idx in to_remove.iter().rev() {
            // Remove primitives in reverse order to keep indices stable within this flare
            let mut prim_indices = self.flares[flare_idx].primitive_indices.clone();
            prim_indices.sort_unstable();
            for &prim_idx in prim_indices.iter().rev() {
                if prim_idx < primitives.len() {
                    primitives.remove(prim_idx);

                    // Adjust all other flare primitive indices
                    for f in &mut self.flares {
                        for idx in &mut f.primitive_indices {
                            if *idx > prim_idx {
                                *idx -= 1;
                            }
                        }
                    }
                }
            }

            self.flares.remove(flare_idx);
        }
    }

    /// Delete a user-selected primitive, or its whole torch when it belongs to
    /// one, preserving the remaining torches' indices into the shared list.
    pub fn remove_primitive(&mut self, primitives: &mut Vec<Primitive>, index: usize) {
        if index >= primitives.len() {
            return;
        }
        let mut indices = if let Some(flare) = self
            .flares
            .iter()
            .position(|f| f.primitive_indices.contains(&index))
        {
            self.flares.remove(flare).primitive_indices
        } else {
            vec![index]
        };
        indices.sort_unstable();
        indices.dedup();
        for index in indices.into_iter().rev() {
            primitives.remove(index);
            for flare in &mut self.flares {
                for remaining in &mut flare.primitive_indices {
                    if *remaining > index {
                        *remaining -= 1;
                    }
                }
            }
        }
    }

    pub fn clear(&mut self, primitives: &mut Vec<Primitive>) {
        let mut prim_indices: Vec<usize> = self
            .flares
            .iter()
            .flat_map(|f| f.primitive_indices.iter().copied())
            .collect();
        prim_indices.sort_unstable();
        prim_indices.dedup();
        for &idx in prim_indices.iter().rev() {
            if idx < primitives.len() {
                primitives.remove(idx);
            }
        }
        self.flares.clear();
    }

    pub fn flare_count(&self) -> usize {
        self.flares.len()
    }

    pub fn is_flare_primitive(&self, index: usize) -> bool {
        self.flares.iter().any(|f| f.primitive_indices.contains(&index))
    }

    pub fn set_intensity(&mut self, intensity: f32) {
        let clamped = intensity.max(0.0);
        self.intensity = clamped;
        for flare in &mut self.flares {
            flare.base_intensity = clamped;
        }
    }

    pub fn set_primitive_intensity(&mut self, index: usize, intensity: f32) {
        let clamped = intensity.max(0.0);
        if let Some(flare) = self
            .flares
            .iter_mut()
            .find(|f| f.primitive_indices.contains(&index))
        {
            let fade = if flare.lifetime < FADE_DURATION {
                (flare.lifetime / FADE_DURATION).max(0.0)
            } else {
                1.0
            };
            flare.base_intensity = if fade > 1e-6 { clamped / fade } else { clamped };
        }
    }

    /// Get debug vertices for the collision mesh (if built).
    pub fn collision_debug_vertices(&self) -> Option<Vec<rmesh_compositor::PrimitiveVertex>> {
        self.collision_mesh.as_ref().map(|m| m.to_debug_vertices())
    }

    /// Upload debug geometry only when requested, retaining the dirty flag while hidden.
    pub fn upload_collision_debug(&mut self, device: &wgpu::Device, geometry: &mut rmesh_compositor::PrimitiveGeometry) {
        if self.show_collision_mesh && self.collision_mesh_dirty {
            let vertices = self.collision_debug_vertices().unwrap_or_default();
            geometry.set_collision_mesh(device, &vertices);
            self.collision_mesh_dirty = false;
        }
    }

    pub fn collision_triangle_count(&self) -> usize {
        self.collision_mesh
            .as_ref()
            .map_or(0, |m| m.triangle_count())
    }

    /// Borrow the active collision BVH if built.
    pub fn collision_mesh(&self) -> Option<&CollisionMesh> {
        self.collision_mesh.as_ref()
    }

    /// Borrow the optical-opacity (`alpha >= 0.35`) walkable ground collision mesh,
    /// falling back to the raw-density collision mesh if not yet built.
    pub fn walk_collision_mesh(&self) -> Option<&CollisionMesh> {
        self.walk_collision_mesh
            .as_ref()
            .or(self.collision_mesh.as_ref())
    }

    /// Lazily build an optical-opacity (`alpha >= 0.35`) collision mesh for character grounding
    /// so walking boots plant on the visible opaque surface rather than wispy low-density air tets.
    pub fn ensure_walk_collision_mesh(&mut self, scene_data: &rmesh_data::SceneData) {
        if scene_data.tet_count == 0 || self.walk_collision_mesh.is_some() {
            return;
        }
        self.walk_collision_mesh = Some(CollisionMesh::build_alpha(scene_data, 0.35, 0));
    }

    pub fn configure_model(&mut self, scene: &rmesh_anim::GltfScene) {
        self.flare_mesh_count = scene.meshes.len();
        self.has_flare_model = !scene.meshes.is_empty();
        self.flare_material_indices = (0..scene.meshes.len())
            .map(|i| if i < scene.materials.len() { i } else { 0 })
            .collect();
    }

    /// Load the flare 3D model from a glTF file. Returns the converted mesh vertices
    /// and material data for upload to the GPU. Call this once at startup.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_model(&mut self, path: &Path) -> Option<rmesh_anim::gltf_loader::GltfScene> {
        match rmesh_anim::gltf_loader::load_gltf(path) {
            Ok(scene) => {
                self.configure_model(&scene);
                Some(scene)
            }
            Err(e) => {
                log::error!("Failed to load flare model from {:?}: {}", path, e);
                None
            }
        }
    }
}

/// Compute a rotation quaternion that orients the model's bright (cap) end
/// toward the camera by making the dim end lead the velocity. The bright cap
/// is at +Y in the source Y-up model; `yup_to_colmap` ([x,y,z] → [x,z,-y])
/// puts it at -Z in COLMAP. Mapping +Z onto `dir` rotates the cap to -dir
/// (back toward the user) while the dim end embeds in the wall on impact.
fn dir_to_rotation(dir: Vec3) -> Quat {
    if dir.length_squared() < 1e-8 {
        return Quat::IDENTITY;
    }
    let dir = dir.normalize();
    Quat::from_rotation_arc(Vec3::Z, dir)
}

// -----------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deleting_primitives_keeps_torch_indices_and_lights_together() {
        let mut system = FlareSystem::default();
        system.has_flare_model = true;
        system.flare_mesh_count = 2;
        let mut primitives = vec![Primitive::new(PrimitiveKind::Cube, "User cube")];
        let mut id = 0;
        for _ in 0..2 {
            system.shoot(Vec3::ZERO, Vec3::X, &mut primitives, &mut id);
        }
        system.remove_primitive(&mut primitives, 0);
        assert_eq!(system.flares[0].primitive_indices, vec![0, 1, 2]);
        assert_eq!(system.flares[1].primitive_indices, vec![3, 4, 5]);
        // Selecting one mesh removes its attached light and other mesh too.
        system.remove_primitive(&mut primitives, 1);
        assert_eq!(system.flare_count(), 1);
        assert_eq!(system.flares[0].primitive_indices, vec![0, 1, 2]);
        assert_eq!(primitives.len(), 3);
        assert_eq!(
            primitives
                .iter()
                .filter(|p| p.kind == PrimitiveKind::PointLight)
                .count(),
            1
        );
        system.clear(&mut primitives);
        assert!(primitives.is_empty());
    }

    #[test]
    fn modeled_torch_light_follows_fades_and_is_removed() {
        let scene = rmesh_util::test_util::build_test_scene(
            vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            vec![0, 1, 2, 3],
            vec![0.0],
            vec![0.0; 3],
        );
        for modeled in [false, true] {
            let mut system = FlareSystem::default();
            system.has_flare_model = modeled;
            system.flare_mesh_count = 2;
            let mut primitives = vec![];
            let mut id = 0;
            system.shoot(Vec3::splat(10.0), Vec3::X, &mut primitives, &mut id);
            assert_eq!(
                primitives
                    .iter()
                    .filter(|p| p.kind == PrimitiveKind::PointLight)
                    .count(),
                1
            );
            let spawned_light = primitives.iter().find(|p| p.kind == PrimitiveKind::PointLight).unwrap();
            let spawn_expected = Vec3::splat(10.0) - if modeled {
                Vec3::X * FLARE_LIGHT_OFFSET.length()
            } else { Vec3::ZERO };
            assert!((spawned_light.transform.position - spawn_expected).length() < 1e-6);
            system.flares[0].lifetime = FADE_DURATION;
            system.tick(0.1, &mut primitives, &scene);
            let light = primitives
                .iter()
                .find(|p| p.kind == PrimitiveKind::PointLight)
                .unwrap();
            assert_ne!(light.transform.position, Vec3::splat(10.0));
            let expected = system.flares[0].position + if modeled {
                dir_to_rotation(system.flares[0].last_dir) * FLARE_LIGHT_OFFSET
            } else { Vec3::ZERO };
            assert!((light.transform.position - expected).length() < 1e-6);
            if modeled {
                // The glowing end trails the velocity; the dim end hits first.
                assert!((light.transform.position - system.flares[0].position)
                    .dot(system.flares[0].last_dir) < 0.0);
            }
            assert!(light.color.unwrap()[3] < FLARE_INTENSITY);
            system.flares[0].lifetime = 0.0;
            system.tick(0.1, &mut primitives, &scene);
            assert!(primitives.is_empty());
            system.shoot(Vec3::ZERO, Vec3::X, &mut primitives, &mut id);
            system.clear(&mut primitives);
            assert!(primitives.is_empty());
        }
    }

    #[test]
    fn torch_intensity_defaults_in_low_range_and_persists_across_ticks() {
        let scene = rmesh_util::test_util::build_test_scene(
            vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            vec![0, 1, 2, 3],
            vec![0.0],
            vec![0.0; 3],
        );
        let mut system = FlareSystem::default();
        system.has_flare_model = true;
        system.flare_mesh_count = 2;
        assert!(
            (0.1..=1.0).contains(&system.intensity),
            "default torch intensity {} should be in 0.1..=1.0",
            system.intensity
        );

        let mut primitives = vec![Primitive::new(PrimitiveKind::PointLight, "Scene light")];
        let mut id = 0;
        system.shoot(Vec3::splat(10.0), Vec3::X, &mut primitives, &mut id);

        assert!(!system.is_flare_primitive(0));
        let light_idx = primitives
            .iter()
            .enumerate()
            .skip(1)
            .find(|(_, p)| p.kind == PrimitiveKind::PointLight)
            .unwrap()
            .0;
        assert!(system.is_flare_primitive(light_idx));
        assert!((primitives[light_idx].color.unwrap()[3] - system.intensity).abs() < 1e-6);

        // Editing the individual flare light's intensity must survive tick().
        system.set_primitive_intensity(light_idx, 0.25);
        system.tick(0.1, &mut primitives, &scene);
        assert!((primitives[light_idx].color.unwrap()[3] - 0.25).abs() < 1e-6);

        // Updating the system intensity updates active flares as well.
        system.set_intensity(0.8);
        system.tick(0.1, &mut primitives, &scene);
        assert!((primitives[light_idx].color.unwrap()[3] - 0.8).abs() < 1e-6);
    }

    /// Two tets sharing the face (v0, v1, v2). Vertices are shared by index so
    /// the shared face really is one face, not two coincident ones.
    fn two_tets_sharing_a_face(densities: [f32; 2]) -> (Vec<u32>, Vec<f32>) {
        // Verts 0,1,2 form the shared face; 3 and 4 are the apexes either side.
        let indices = vec![0, 1, 2, 3, 0, 1, 2, 4];
        (indices, densities.to_vec())
    }

    #[test]
    fn boundary_faces_drop_the_shared_face() {
        let (indices, densities) = two_tets_sharing_a_face([1.0, 1.0]);
        let faces = extract_boundary_faces(&indices, &densities, 2, 0.5, 0);

        // 8 faces total, minus the one interior face counted from both sides.
        assert_eq!(
            faces.len(),
            6,
            "expected a closed 6-face surface: {faces:?}"
        );

        // Every face must belong to one of the two tets, and no (tet, face)
        // pair may repeat.
        let mut seen = std::collections::HashSet::new();
        for &packed in &faces {
            let (tet, face) = unpack_face(packed);
            assert!(tet < 2, "face id {packed} names tet {tet}");
            assert!(face < 4, "face id {packed} names face {face}");
            assert!(seen.insert(packed), "duplicate face id {packed}");
        }
    }

    #[test]
    fn threshold_excludes_sparse_tets() {
        let (indices, densities) = two_tets_sharing_a_face([1.0, 0.1]);

        // Above the second tet's density: only the first tet is solid, so its
        // formerly-interior face becomes boundary and all 4 of its faces show.
        let faces = extract_boundary_faces(&indices, &densities, 2, 0.5, 0);
        assert_eq!(faces.len(), 4);
        for &packed in &faces {
            assert_eq!(unpack_face(packed).0, 0, "sparse tet leaked into the shell");
        }

        // Below both: back to the shared 6-face surface.
        assert_eq!(
            extract_boundary_faces(&indices, &densities, 2, 0.05, 0).len(),
            6
        );

        // Above both: nothing is solid, so there is no shell at all. This is the
        // case the render path must survive — it draws zero faces rather than an
        // empty depth bound that would cull the whole scene.
        assert!(extract_boundary_faces(&indices, &densities, 2, 10.0, 0).is_empty());
    }

    #[test]
    fn erosion_deletes_structures_thinner_than_it() {
        // Both tets sit on the surface — a two-tet slab has no interior — so one
        // erosion step consumes the whole thing. This is the case the erosion
        // knob exists for: a structure this thin is nearly transparent in the
        // volume, so an opaque shell over it both looks wrong and wrongly
        // occludes whatever is behind it.
        let (indices, densities) = two_tets_sharing_a_face([1.0, 1.0]);
        assert_eq!(
            extract_boundary_faces(&indices, &densities, 2, 0.5, 0).len(),
            6
        );
        assert!(
            extract_boundary_faces(&indices, &densities, 2, 0.5, 1).is_empty(),
            "one erosion step should peel a two-tet slab away entirely"
        );
        // Eroding past empty must terminate, not spin or panic.
        assert!(extract_boundary_faces(&indices, &densities, 2, 0.5, 9).is_empty());
    }

    #[test]
    fn boundary_faces_are_deterministic() {
        // The extractor now emits in ascending packed-id order by construction,
        // so this holds without a sort. Still worth pinning: a rebuild at an
        // unchanged threshold must not reshuffle the draw, and the adjacency it
        // walks is built by bucketing, which is order-sensitive to get right.
        let (indices, densities) = two_tets_sharing_a_face([1.0, 1.0]);
        let a = extract_boundary_faces(&indices, &densities, 2, 0.5, 0);
        let b = extract_boundary_faces(&indices, &densities, 2, 0.5, 0);
        assert_eq!(a, b);
        assert!(a.windows(2).all(|w| w[0] < w[1]), "not sorted: {a:?}");
    }

    /// Build a minimal SceneData with the given tets.
    fn make_scene(tets: &[([Vec3; 4], f32)]) -> rmesh_data::SceneData {
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        let mut densities = Vec::new();

        for (i, (verts, density)) in tets.iter().enumerate() {
            let base = (i * 4) as u32;
            for v in verts {
                vertices.push(v.x);
                vertices.push(v.y);
                vertices.push(v.z);
            }
            indices.extend_from_slice(&[base, base + 1, base + 2, base + 3]);
            densities.push(*density);
        }

        let tet_count = tets.len() as u32;
        let vertex_count = (tets.len() * 4) as u32;
        let circumdata = compute_test_circumdata(&vertices, &indices, tet_count as usize);

        rmesh_data::SceneData {
            vertices,
            indices,
            densities,
            color_grads: vec![0.0; tets.len() * 3],
            circumdata,
            start_pose: [0.0; 7],
            vertex_count,
            tet_count,
            visibility: None,
        }
    }

    fn compute_test_circumdata(vertices: &[f32], indices: &[u32], tet_count: usize) -> Vec<f32> {
        let mut circumdata = vec![0.0f32; tet_count * 4];
        for t in 0..tet_count {
            let i0 = indices[t * 4] as usize;
            let i1 = indices[t * 4 + 1] as usize;
            let i2 = indices[t * 4 + 2] as usize;
            let i3 = indices[t * 4 + 3] as usize;
            let v0 = glam::DVec3::new(
                vertices[i0 * 3] as f64,
                vertices[i0 * 3 + 1] as f64,
                vertices[i0 * 3 + 2] as f64,
            );
            let v1 = glam::DVec3::new(
                vertices[i1 * 3] as f64,
                vertices[i1 * 3 + 1] as f64,
                vertices[i1 * 3 + 2] as f64,
            );
            let v2 = glam::DVec3::new(
                vertices[i2 * 3] as f64,
                vertices[i2 * 3 + 1] as f64,
                vertices[i2 * 3 + 2] as f64,
            );
            let v3 = glam::DVec3::new(
                vertices[i3 * 3] as f64,
                vertices[i3 * 3 + 1] as f64,
                vertices[i3 * 3 + 2] as f64,
            );
            let a = v1 - v0;
            let b = v2 - v0;
            let c = v3 - v0;
            let denom = 2.0 * a.dot(b.cross(c));
            if denom.abs() < 1e-10 {
                let center = 0.25 * (v0 + v1 + v2 + v3);
                circumdata[t * 4] = center.x as f32;
                circumdata[t * 4 + 1] = center.y as f32;
                circumdata[t * 4 + 2] = center.z as f32;
                circumdata[t * 4 + 3] = 1e20;
            } else {
                let aa = a.dot(a);
                let bb = b.dot(b);
                let cc = c.dot(c);
                let rel = (aa * b.cross(c) + bb * c.cross(a) + cc * a.cross(b)) / denom;
                let center = v0 + rel;
                circumdata[t * 4] = center.x as f32;
                circumdata[t * 4 + 1] = center.y as f32;
                circumdata[t * 4 + 2] = center.z as f32;
                circumdata[t * 4 + 3] = rel.dot(rel) as f32;
            }
        }
        circumdata
    }

    fn unit_tet() -> [Vec3; 4] {
        [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        ]
    }

    // -----------------------------------------------------------------------
    // CollisionMesh extraction
    // -----------------------------------------------------------------------

    #[test]
    fn collision_mesh_single_tet_has_4_faces() {
        let scene = make_scene(&[(unit_tet(), 1.0)]);
        let mesh = CollisionMesh::build(&scene, 0.1);
        // A single dense tet has 4 boundary faces (no shared faces)
        assert_eq!(mesh.triangle_count(), 4);
    }

    #[test]
    fn collision_mesh_skips_low_density() {
        let scene = make_scene(&[(unit_tet(), 0.05)]);
        let mesh = CollisionMesh::build(&scene, 0.1);
        assert_eq!(mesh.triangle_count(), 0);
    }

    #[test]
    fn collision_mesh_two_adjacent_tets_share_face() {
        // Two tets sharing face (v0, v1, v2), different apex vertices.
        // They share vertices 0,1,2. Tet A has apex at (0,0,1), tet B at (0,0,-1).
        // Two tets sharing face (v0,v1,v2). Must use same vertex indices
        // for the shared face so the face map detects the match.
        let vertices = vec![
            0.0, 0.0, 0.0, // v0
            1.0, 0.0, 0.0, // v1
            0.0, 1.0, 0.0, // v2
            0.0, 0.0, 1.0, // v3 (apex A)
            0.0, 0.0, -1.0, // v4 (apex B)
        ];
        let indices = vec![
            0, 1, 2, 3, // tet A
            0, 1, 2, 4, // tet B — shares face (0,1,2) with tet A
        ];
        let densities = vec![1.0, 1.0];
        let circumdata = compute_test_circumdata(&vertices, &indices, 2);

        let scene = rmesh_data::SceneData {
            vertices,
            indices,
            densities,
            color_grads: vec![0.0; 6],
            circumdata,
            start_pose: [0.0; 7],
            vertex_count: 5,
            tet_count: 2,
            visibility: None,
        };

        let mesh = CollisionMesh::build(&scene, 0.1);
        // Each tet has 4 faces = 8 total. 1 face is shared → 8 - 2 = 6 boundary faces.
        assert_eq!(mesh.triangle_count(), 6);
    }

    // -----------------------------------------------------------------------
    // Ray-segment collision (the tunneling fix)
    // -----------------------------------------------------------------------

    #[test]
    fn ray_hits_single_tet_surface() {
        let scene = make_scene(&[(unit_tet(), 1.0)]);
        let mesh = CollisionMesh::build(&scene, 0.1);

        // Shoot ray from outside toward the tet
        let origin = Vec3::new(-1.0, 0.1, 0.1);
        let dir = Vec3::X; // +X
        let hit = mesh.ray_intersect(origin, dir, 10.0);
        assert!(hit.is_some(), "ray should hit the tet surface");
        let t = hit.unwrap();
        assert!(t > 0.9 && t < 1.1, "hit distance should be ~1.0, got {}", t);
    }

    #[test]
    fn ray_misses_tet() {
        let scene = make_scene(&[(unit_tet(), 1.0)]);
        let mesh = CollisionMesh::build(&scene, 0.1);

        // Shoot ray that clearly misses
        let origin = Vec3::new(-1.0, 5.0, 5.0);
        let dir = Vec3::X;
        let hit = mesh.ray_intersect(origin, dir, 10.0);
        assert!(hit.is_none(), "ray should miss");
    }

    #[test]
    fn ray_catches_thin_tet_surface() {
        // This is the tunneling test: a thin tet that the old point-check missed.
        let thin_tet = [
            Vec3::new(5.0, -0.5, -0.5),
            Vec3::new(5.02, -0.5, -0.5),
            Vec3::new(5.0, 0.5, -0.5),
            Vec3::new(5.0, 0.0, 0.5),
        ];
        let scene = make_scene(&[(thin_tet, 1.0)]);
        let mesh = CollisionMesh::build(&scene, 0.1);
        assert!(mesh.triangle_count() > 0, "should have boundary faces");

        // Ray from origin going +X, simulating a flare trajectory
        let origin = Vec3::new(0.0, 0.0, 0.0);
        let dir = Vec3::X;
        let hit = mesh.ray_intersect(origin, dir, 10.0);
        assert!(
            hit.is_some(),
            "ray should catch the thin tet surface (tunneling fix)"
        );
    }

    // -----------------------------------------------------------------------
    // Full tick integration with ray-segment collision
    // -----------------------------------------------------------------------

    #[test]
    fn tick_flare_hits_small_tet_surface() {
        // Small tet that the old point-in-tet approach would tunnel through.
        // Placed at x=0.3 so gravity drift stays small even with TIME_SCALE.
        let small_tet = [
            Vec3::new(0.3, -0.5, -0.5),
            Vec3::new(0.32, -0.5, -0.5),
            Vec3::new(0.3, 0.5, -0.5),
            Vec3::new(0.3, 0.0, 0.5),
        ];
        let scene = make_scene(&[(small_tet, 1.0)]);

        let mut system = FlareSystem::default();
        system.density_threshold = 0.1;
        let mut primitives = Vec::new();
        let mut next_id = 0u32;

        // Shoot directly at it
        let cam_pos = Vec3::new(0.0, 0.0, 0.0);
        let cam_fwd = Vec3::X;
        system.shoot(cam_pos, cam_fwd, &mut primitives, &mut next_id);

        let dt = 1.0 / 60.0;
        let mut stuck = false;
        for _ in 0..6000 {
            system.tick(dt, &mut primitives, &scene);
            if system.flares.iter().any(|f| f.stuck) {
                stuck = true;
                break;
            }
        }

        assert!(
            stuck,
            "flare should hit the small tet surface (ray-segment collision)"
        );
    }

    #[test]
    fn tick_flare_hits_big_tet() {
        let big_tet = [
            Vec3::new(-5.0, -5.0, -5.0),
            Vec3::new(15.0, -5.0, -5.0),
            Vec3::new(-5.0, 15.0, -5.0),
            Vec3::new(-5.0, -5.0, 15.0),
        ];
        let scene = make_scene(&[(big_tet, 1.0)]);

        let mut system = FlareSystem::default();
        let mut primitives = Vec::new();
        let mut next_id = 0u32;

        system.shoot(
            Vec3::new(-10.0, 0.0, 0.0),
            Vec3::X,
            &mut primitives,
            &mut next_id,
        );

        let dt = 1.0 / 60.0;
        let mut stuck = false;
        for _ in 0..6000 {
            system.tick(dt, &mut primitives, &scene);
            if system.flares.iter().any(|f| f.stuck) {
                stuck = true;
                break;
            }
        }

        assert!(stuck, "flare should hit the big tet");
    }

    // -----------------------------------------------------------------------
    // BVH ray intersection primitives
    // -----------------------------------------------------------------------

    #[test]
    fn ray_triangle_basic() {
        let v0 = Vec3::ZERO;
        let v1 = Vec3::new(1.0, 0.0, 0.0);
        let v2 = Vec3::new(0.0, 1.0, 0.0);

        // Hit from -Z side
        let hit = ray_triangle(Vec3::new(0.2, 0.2, -1.0), Vec3::Z, v0, v1, v2);
        assert!(hit.is_some());
        assert!((hit.unwrap() - 1.0).abs() < 1e-4);

        // Miss (ray parallel to triangle)
        let miss = ray_triangle(Vec3::new(0.2, 0.2, 0.0), Vec3::X, v0, v1, v2);
        assert!(miss.is_none());
    }
}
