// One-time normal-gated bilateral Laplacian smoothing of per-vertex hemispherical Sky AO
// (bent normal + sky_vis). Eliminates 16-ray Monte Carlo speckle on flat/curved walls
// while keeping sharp (>37 deg) corners, thin sheets, and contact shadows crisp.

struct SmoothParams {
    count: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

@group(0) @binding(0) var<uniform> params: SmoothParams;
@group(0) @binding(1) var<storage, read> normals: array<f32>;
@group(0) @binding(2) var<storage, read> adj_offsets: array<u32>;
@group(0) @binding(3) var<storage, read> adj_neighbors: array<u32>;
@group(0) @binding(4) var<storage, read> sky_ao_in: array<vec2u>;
@group(0) @binding(5) var<storage, read_write> sky_ao_out: array<vec2u>;

fn unpack_ao(p: vec2u) -> vec4f {
    let xy = unpack2x16float(p.x);
    let zw = unpack2x16float(p.y);
    return vec4f(xy.x, xy.y, zw.x, zw.y);
}

fn load_n(i: u32) -> vec3f {
    return vec3f(normals[3u * i], normals[3u * i + 1u], normals[3u * i + 2u]);
}

@compute @workgroup_size(64)
fn smooth_sky_ao(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x + id.y * 65535u * 64u;
    if (i >= params.count) {
        return;
    }
    let cur_p = sky_ao_in[i];
    let raw_i = load_n(i);
    let len_i = length(raw_i);
    if (len_i < 1e-8) {
        sky_ao_out[i] = cur_p;
        return;
    }
    let n_i = -raw_i / len_i;
    let cur = unpack_ao(cur_p);
    let start = adj_offsets[i];
    let end = adj_offsets[i + 1u];
    var vis_acc = 0.0;
    var bent_acc = vec3f(0.0);
    var w_sum = 0.0;
    for (var e = start; e < end; e++) {
        let j = adj_neighbors[e];
        let raw_j = load_n(j);
        let len_j = length(raw_j);
        if (len_j < 1e-8) {
            continue;
        }
        let n_j = -raw_j / len_j;
        let cos_n = dot(n_i, n_j);
        if (cos_n > 0.80) {
            let w = exp(-(1.0 - min(cos_n, 1.0)) * (1.0 / 0.06));
            let ao_j = unpack_ao(sky_ao_in[j]);
            vis_acc += w * clamp(ao_j.w, 0.0, 1.0);
            bent_acc += w * ao_j.xyz;
            w_sum += w;
        }
    }
    if (w_sum <= 1e-4) {
        sky_ao_out[i] = cur_p;
        return;
    }
    let inv_w = 1.0 / w_sum;
    let vis_new = mix(clamp(cur.w, 0.0, 1.0), vis_acc * inv_w, 0.55);
    let bent_avg = bent_acc * inv_w;
    let bent_mix = mix(cur.xyz, bent_avg, 0.55);
    let bl = length(bent_mix);
    let bent_new = select(n_i, bent_mix / max(bl, 1e-8), bl > 1e-5);
    sky_ao_out[i] = vec2u(
        pack2x16float(bent_new.xy),
        pack2x16float(vec2f(bent_new.z, vis_new)),
    );
}
