// View-first active vertex set extraction (Layer 2A):
// 1. mark_visible_verts: marks all 4 vertices of every active tet overlapping the camera frustum
//    (or touched by the reflection probes' cell_seen bitset).
// 2. compact_active_verts: preserves Morton order per 64-thread workgroup and writes
//    active_meta[0].x = active_count, active_meta[1 + slot] = vertex_meta[work].
// 3. finalize_active_dispatch: writes indirect dispatch args for full / coarse / refine passes.

struct ViewParams {
    vp_col0: vec4f,
    vp_col1: vec4f,
    vp_col2: vec4f,
    vp_col3: vec4f,
    counts: vec4u, // [tet_count, meta_count, adaptive_stride, include_cell_seen]
    margin: vec4f, // [ndc_margin, 0, 0, 0]
}

@group(0) @binding(0) var<uniform> vp_params: ViewParams;
@group(0) @binding(1) var<storage, read> vertices: array<f32>;
@group(0) @binding(2) var<storage, read> indices: array<vec4u>;
@group(0) @binding(3) var<storage, read> vertex_meta: array<vec4u>;
@group(0) @binding(4) var<storage, read_write> vert_bits: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> active_meta: array<vec4u>;
@group(0) @binding(6) var<storage, read_write> active_counter: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read> cell_seen: array<u32>;
@group(0) @binding(8) var<storage, read_write> indirect_args: array<u32>;

fn load_v(i: u32) -> vec3f {
    return vec3f(vertices[3u * i], vertices[3u * i + 1u], vertices[3u * i + 2u]);
}

fn project(p: vec3f) -> vec4f {
    return vp_params.vp_col0 * p.x + vp_params.vp_col1 * p.y + vp_params.vp_col2 * p.z + vp_params.vp_col3;
}

@compute @workgroup_size(64)
fn mark_visible_verts(@builtin(global_invocation_id) id: vec3u) {
    let t = id.x + id.y * 65535u * 64u;
    if (t >= vp_params.counts.x) { return; }

    var keep = false;
    if (vp_params.counts.w != 0u) {
        keep = ((cell_seen[t >> 5u] >> (t & 31u)) & 1u) != 0u;
    }

    let ids = indices[t];
    if (!keep) {
        let c0 = project(load_v(ids.x));
        let c1 = project(load_v(ids.y));
        let c2 = project(load_v(ids.z));
        let c3 = project(load_v(ids.w));
        let m = vp_params.margin.x;
        let all_behind = (c0.w <= 0.0) && (c1.w <= 0.0) && (c2.w <= 0.0) && (c3.w <= 0.0);
        let any_behind = (c0.w <= 0.0) || (c1.w <= 0.0) || (c2.w <= 0.0) || (c3.w <= 0.0);
        if (all_behind) {
            keep = false;
        } else if (any_behind) {
            keep = true;
        } else {
            let out_near = (c0.z < 0.0) && (c1.z < 0.0) && (c2.z < 0.0) && (c3.z < 0.0);
            let out_far = (c0.z > c0.w) && (c1.z > c1.w) && (c2.z > c2.w) && (c3.z > c3.w);
            let out_l = (c0.x < -m * c0.w) && (c1.x < -m * c1.w) && (c2.x < -m * c2.w) && (c3.x < -m * c3.w);
            let out_r = (c0.x > m * c0.w) && (c1.x > m * c1.w) && (c2.x > m * c2.w) && (c3.x > m * c3.w);
            let out_b = (c0.y < -m * c0.w) && (c1.y < -m * c1.w) && (c2.y < -m * c2.w) && (c3.y < -m * c3.w);
            let out_t = (c0.y > m * c0.w) && (c1.y > m * c1.w) && (c2.y > m * c2.w) && (c3.y > m * c3.w);
            keep = !(out_near || out_far || out_l || out_r || out_b || out_t);
        }
    }

    if (keep) {
        atomicOr(&vert_bits[ids.x >> 5u], 1u << (ids.x & 31u));
        atomicOr(&vert_bits[ids.y >> 5u], 1u << (ids.y & 31u));
        atomicOr(&vert_bits[ids.z >> 5u], 1u << (ids.z & 31u));
        atomicOr(&vert_bits[ids.w >> 5u], 1u << (ids.w & 31u));
    }
}

var<workgroup> wg_flags: array<u32, 64>;
var<workgroup> wg_base: u32;

@compute @workgroup_size(64)
fn compact_active_verts(
    @builtin(global_invocation_id) id: vec3u,
    @builtin(local_invocation_index) lid: u32,
) {
    let work = id.x + id.y * 65535u * 64u;
    var is_active = 0u;
    var vm = vec4u(0u);
    if (work < vp_params.counts.y) {
        vm = vertex_meta[work];
        let v = vm.z;
        let bits = atomicLoad(&vert_bits[v >> 5u]);
        if (((bits >> (v & 31u)) & 1u) != 0u) {
            is_active = 1u;
        }
    }
    wg_flags[lid] = is_active;
    workgroupBarrier();

    // Exclusive prefix sum across 64 threads preserves exact Morton order inside each chunk.
    var off = 0u;
    for (var j = 0u; j < lid; j++) {
        off += wg_flags[j];
    }
    if (lid == 63u) {
        let total_wg = off + is_active;
        if (total_wg > 0u) {
            wg_base = atomicAdd(&active_counter[0], total_wg);
        } else {
            wg_base = 0u;
        }
    }
    workgroupBarrier();

    if (is_active != 0u) {
        active_meta[1u + wg_base + off] = vm;
    }
}

@compute @workgroup_size(1)
fn finalize_active_dispatch() {
    let n = atomicLoad(&active_counter[0]);
    active_meta[0] = vec4u(n, 0u, 0u, 0u);
    let stride = max(vp_params.counts.z, 1u);
    // [0..3]: full/refine indirect dispatch args (gx, gy, gz)
    let groups_full = (n + 63u) / 64u;
    let gx_f = min(groups_full, 65535u);
    let gy_f = select(1u, (groups_full + 65534u) / 65535u, groups_full > 0u);
    indirect_args[0] = gx_f;
    indirect_args[1] = gy_f;
    indirect_args[2] = 1u;
    // [4..7]: coarse pass indirect dispatch args (16-byte aligned at byte offset 16)
    let n_coarse = select(0u, (n + stride - 1u) / stride, n > 0u);
    let groups_c = (n_coarse + 63u) / 64u;
    let gx_c = min(groups_c, 65535u);
    let gy_c = select(1u, (groups_c + 65534u) / 65535u, groups_c > 0u);
    indirect_args[4] = gx_c;
    indirect_args[5] = gy_c;
    indirect_args[6] = 1u;
}
