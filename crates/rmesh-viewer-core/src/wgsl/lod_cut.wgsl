// Stateless Monotonic Progressive Delaunay DAG LOD cut evaluation.
//
// Pass 1 (`eval_lod_nodes`): 1 thread per 32 collapse nodes -> bitpacked `collapsed_bits`.
//   Node k is collapsed iff `tau > 0 && eff_err[k] / max(length(center[k] - eye) - radius[k], 1e-4) < tau`.
//   Monotonic enclosing spheres + monotonic eff_err built offline guarantee
//   `collapsed(parent) => collapsed(child)` automatically with ZERO DAG traversal!
//
// Pass 2 (`eval_lod_tet_mask`): 1 thread per 32 pool tets -> writes `tet_visibility[word]`
//   combining `base_mask[word]` with `(birth < 0 || collapsed[birth]) && (death < 0 || !collapsed[death])`,
//   and atomically accumulates total active tets into `stats[0]`.

struct LodParams {
    eye_tau: vec4<f32>,      // xyz = camera eye, w = tau (angular error threshold; <= 0 => full D_0)
    counts: vec4<u32>,       // x = num_nodes, y = pool_tet_count, z = node_words, w = tet_words
};

@group(0) @binding(0) var<uniform> params: LodParams;
// Packed 5 floats per node: [cx, cy, cz, radius, eff_err]
@group(0) @binding(1) var<storage, read> lod_nodes: array<f32>;
@group(0) @binding(2) var<storage, read_write> collapsed_bits: array<u32>;
@group(0) @binding(3) var<storage, read> tet_bd: array<vec2<i32>>;
@group(0) @binding(4) var<storage, read> base_mask: array<u32>;
@group(0) @binding(5) var<storage, read_write> tet_visibility: array<u32>;
@group(0) @binding(6) var<storage, read_write> stats: array<atomic<u32>>;

@compute @workgroup_size(64)
fn eval_lod_nodes(@builtin(global_invocation_id) id: vec3<u32>) {
    let word = id.x + id.y * 65535u * 64u;
    if (word >= params.counts.z) {
        return;
    }
    let num_nodes = params.counts.x;
    let eye = params.eye_tau.xyz;
    let tau = params.eye_tau.w;
    var bits = 0u;
    if (tau > 0.0) {
        let base_k = word * 32u;
        let end_k = min(base_k + 32u, num_nodes);
        for (var k = base_k; k < end_k; k++) {
            let off = k * 5u;
            let c = vec3<f32>(lod_nodes[off], lod_nodes[off + 1u], lod_nodes[off + 2u]);
            let rad = lod_nodes[off + 3u];
            let err = lod_nodes[off + 4u];
            let dist = max(length(c - eye) - rad, 1e-4);
            if ((err / dist) < tau) {
                bits |= (1u << (k - base_k));
            }
        }
    }
    collapsed_bits[word] = bits;
    if (bits != 0u) {
        atomicAdd(&stats[1], countOneBits(bits));
    }
}

fn is_collapsed(node_id: i32) -> bool {
    let u = u32(node_id);
    return (collapsed_bits[u >> 5u] & (1u << (u & 31u))) != 0u;
}

@compute @workgroup_size(64)
fn eval_lod_tet_mask(@builtin(global_invocation_id) id: vec3<u32>) {
    let word = id.x + id.y * 65535u * 64u;
    if (word >= params.counts.w) {
        return;
    }
    let pool_count = params.counts.y;
    let base_t = word * 32u;
    let end_t = min(base_t + 32u, pool_count);
    let bmask = base_mask[word];
    var out_bits = 0u;

    if (bmask != 0u) {
        for (var t = base_t; t < end_t; t++) {
            let bit = 1u << (t - base_t);
            if ((bmask & bit) == 0u) {
                continue;
            }
            let bd = tet_bd[t];
            let b_ok = (bd.x < 0) || is_collapsed(bd.x);
            let d_ok = (bd.y < 0) || !is_collapsed(bd.y);
            if (b_ok && d_ok) {
                out_bits |= bit;
            }
        }
    }
    tet_visibility[word] = out_bits;
    if (out_bits != 0u) {
        atomicAdd(&stats[0], countOneBits(out_bits));
    }
}
