// Compute-based interval shading for energy materials with entry-face albedo textures.
//
// Split-SoA layout within the existing 20*M vec4 interval_vertex_buf and 2*M vec4 interval_tet_data_buf:
//   out_vertices[slot*2 + 0]     : (ndc_xy, z_front, z_back)               [all tets, dense 32 B/vert]
//   out_vertices[slot*2 + 1]     : pack6x16f(d_front, d_back) + b_oz_01    [all tets; total radiance if untextured]
//   out_vertices[10*M + slot]    : pack6x16f(s_front, s_back) + b_oz_23    [textured front-face tets ONLY]
//   out_tet_data[tid]            : (inv_w_min, density, coverage, tet_id or 0x7f7fffffu)
//   out_tet_data[M + tid]        : (opp0 | opp1<<2 | opp2<<4 | opp3<<6, 0, 0, 0) [textured front-face tets ONLY]
//
// Corner 0's unused upper 16 bits in corner_radiance[0..2*M) carry the 4-bit per-face texture mask,
// so ~90% of visible tets (untextured or back-facing textured faces) take the exact dense 2-vec4
// untextured fast path with zero extra storage buffer bindings (8 <= WebGPU baseline).

struct Uniforms {
    vp_col0: vec4<f32>,
    vp_col1: vec4<f32>,
    vp_col2: vec4<f32>,
    vp_col3: vec4<f32>,
    c2w_col0: vec4<f32>,
    c2w_col1: vec4<f32>,
    c2w_col2: vec4<f32>,
    intrinsics: vec4<f32>,
    cam_pos_pad: vec4<f32>,
    screen_width: f32,
    screen_height: f32,
    tet_count: u32,
    step: u32,
    tile_size_u: u32,
    ray_mode: u32,
    min_t: f32,
    sh_degree: u32,
    near_plane: f32,
    far_plane: f32,
    shell_cull_bias: f32,
    shell_cull_flags: u32,
};

struct DrawIndirectArgs {
    vertex_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
};

// Binding 3 layout (in vec4<u32> = 2 corners per element, M = uniforms.tet_count):
//   [0 .. 2*M)    : total corner radiance (corner 0 .y >> 16 carries 4-bit ft_mask)
//   [2*M .. 4*M)  : albedo-free diffuse corner irradiance D_k (valid when ft_mask != 0)
//   [4*M .. 6*M)  : specular + probe corner radiance S_k     (valid when ft_mask != 0)
@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var<storage, read> vertices: array<f32>;
@group(0) @binding(2) var<storage, read> indices: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> corner_radiance: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> densities: array<f32>;
@group(0) @binding(6) var<storage, read> sorted_indices: array<u32>;
@group(0) @binding(7) var<storage, read> indirect_args: DrawIndirectArgs;
@group(0) @binding(8) var<storage, read_write> out_vertices: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read_write> out_tet_data: array<vec4<f32>>;

fn load_f32x3(buf_base: u32) -> vec3<f32> {
    return vec3<f32>(vertices[buf_base], vertices[buf_base + 1u], vertices[buf_base + 2u]);
}

fn unpack_corner(p: vec2<u32>) -> vec3<f32> {
    return vec3<f32>(unpack2x16float(p.x), unpack2x16float(p.y).x);
}

const OPPOSITE_FACE: array<u32, 4> = array<u32, 4>(1u, 2u, 3u, 0u);

const TET_FACES: array<vec4<u32>, 4> = array<vec4<u32>, 4>(
    vec4<u32>(0u, 2u, 1u, 3u),
    vec4<u32>(1u, 2u, 3u, 0u),
    vec4<u32>(0u, 3u, 2u, 1u),
    vec4<u32>(3u, 0u, 1u, 2u),
);

const TET_EDGES: array<vec2<u32>, 6> = array<vec2<u32>, 6>(
    vec2<u32>(0u, 1u),
    vec2<u32>(0u, 2u),
    vec2<u32>(0u, 3u),
    vec2<u32>(1u, 2u),
    vec2<u32>(1u, 3u),
    vec2<u32>(2u, 3u),
);

fn classify_silhouette(p: array<vec2<f32>, 4>) -> u32 {
    for (var v = 0u; v < 4u; v++) {
        let face = TET_FACES[v];
        let a = p[face[0]];
        let b = p[face[1]];
        let c = p[face[2]];
        let pt = p[face[3]];

        let d0 = (b.x - a.x) * (pt.y - a.y) - (b.y - a.y) * (pt.x - a.x);
        let d1 = (c.x - b.x) * (pt.y - b.y) - (c.y - b.y) * (pt.x - b.x);
        let d2 = (a.x - c.x) * (pt.y - c.y) - (a.y - c.y) * (pt.x - c.x);

        let all_pos = d0 >= 0.0 && d1 >= 0.0 && d2 >= 0.0;
        let all_neg = d0 <= 0.0 && d1 <= 0.0 && d2 <= 0.0;

        if all_pos || all_neg {
            return face[3];
        }
    }
    return 4u;
}

fn bary2d(pt: vec2<f32>, a: vec2<f32>, b: vec2<f32>, c: vec2<f32>) -> vec3<f32> {
    let v0 = b - a;
    let v1 = c - a;
    let v2 = pt - a;
    let d00 = dot(v0, v0);
    let d01 = dot(v0, v1);
    let d11 = dot(v1, v1);
    let d20 = dot(v2, v0);
    let d21 = dot(v2, v1);
    let denom = d00 * d11 - d01 * d01;
    let inv_denom = select(0.0, 1.0 / denom, abs(denom) > 1e-10);
    let v = (d11 * d20 - d01 * d21) * inv_denom;
    let w = (d00 * d21 - d01 * d20) * inv_denom;
    return vec3<f32>(1.0 - v - w, v, w);
}

fn line_intersect_t(a1: vec2<f32>, a2: vec2<f32>, b1: vec2<f32>, b2: vec2<f32>) -> f32 {
    let d1 = a2 - a1;
    let d2 = b2 - b1;
    let denom = d1.x * d2.y - d1.y * d2.x;
    if abs(denom) < 1e-10 {
        return -1.0;
    }
    let d = b1 - a1;
    return (d.x * d2.y - d.y * d2.x) / denom;
}

fn find_crossing_edges(p: array<vec2<f32>, 4>) -> vec2<u32> {
    let pairs = array<vec2<u32>, 3>(
        vec2<u32>(0u, 5u),
        vec2<u32>(1u, 4u),
        vec2<u32>(2u, 3u),
    );

    for (var i = 0u; i < 3u; i++) {
        let ea = TET_EDGES[pairs[i].x];
        let eb = TET_EDGES[pairs[i].y];

        let a1 = p[ea.x]; let a2 = p[ea.y];
        let b1 = p[eb.x]; let b2 = p[eb.y];

        let ta = line_intersect_t(a1, a2, b1, b2);
        let tb = line_intersect_t(b1, b2, a1, a2);

        if ta > 0.0 && ta < 1.0 && tb > 0.0 && tb < 1.0 {
            return pairs[i];
        }
    }
    return pairs[0];
}

fn pack_pair_w(a: vec3<f32>, b: vec3<f32>, w_bits: u32) -> vec4<f32> {
    return bitcast<vec4<f32>>(vec4<u32>(
        pack2x16float(a.xy),
        pack2x16float(vec2<f32>(a.z, b.x)),
        pack2x16float(b.yz),
        w_bits,
    ));
}

fn write_vertex_fast(
    slot: u32,
    ndc_xy: vec2<f32>,
    z_front: f32,
    z_back: f32,
    c_front_s: vec3<f32>,
    c_back_s: vec3<f32>,
) {
    out_vertices[slot * 2u + 0u] = vec4<f32>(ndc_xy, z_front, z_back);
    out_vertices[slot * 2u + 1u] = pack_pair_w(c_front_s, c_back_s, 0u);
}

fn write_vertex_ft(
    slot: u32,
    extra_base: u32,
    ndc_xy: vec2<f32>,
    z_front: f32,
    z_back: f32,
    d_front_s: vec3<f32>,
    d_back_s: vec3<f32>,
    s_front_s: vec3<f32>,
    s_back_s: vec3<f32>,
    b_oz: vec4<f32>,
) {
    out_vertices[slot * 2u + 0u] = vec4<f32>(ndc_xy, z_front, z_back);
    out_vertices[slot * 2u + 1u] = pack_pair_w(d_front_s, d_back_s, pack2x16unorm(b_oz.xy));
    out_vertices[extra_base + slot] = pack_pair_w(s_front_s, s_back_s, pack2x16unorm(b_oz.zw));
}

fn write_degenerate_vertex(slot: u32) {
    out_vertices[slot * 2u + 0u] = vec4<f32>(0.0);
}

fn corner_b_oz(vi: u32, s: f32) -> vec4<f32> {
    var b = vec4<f32>(0.0);
    b[vi] = s;
    return b;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let tid = global_id.y * 65535u * 64u + global_id.x;
    let visible_count = indirect_args.instance_count;
    if tid >= visible_count {
        return;
    }

    let v_base = tid * 5u;
    let tet_id = sorted_indices[tid];

    let tet_density = densities[tet_id];
    if tet_density < 1e-6 {
        for (var i = 0u; i < 5u; i++) { write_degenerate_vertex(v_base + i); }
        out_tet_data[tid] = vec4<f32>(0.0);
        return;
    }

    let ids = indices[tet_id];
    let vp = mat4x4<f32>(uniforms.vp_col0, uniforms.vp_col1, uniforms.vp_col2, uniforms.vp_col3);

    var clip: array<vec4<f32>, 4>;
    clip[0] = vp * vec4<f32>(load_f32x3(ids.x * 3u), 1.0);
    clip[1] = vp * vec4<f32>(load_f32x3(ids.y * 3u), 1.0);
    clip[2] = vp * vec4<f32>(load_f32x3(ids.z * 3u), 1.0);
    clip[3] = vp * vec4<f32>(load_f32x3(ids.w * 3u), 1.0);

    if clip[0].w <= 0.0 || clip[1].w <= 0.0 || clip[2].w <= 0.0 || clip[3].w <= 0.0 {
        for (var i = 0u; i < 5u; i++) { write_degenerate_vertex(v_base + i); }
        out_tet_data[tid] = vec4<f32>(0.0);
        return;
    }

    var ndc_xy: array<vec2<f32>, 4>;
    var ndc_z: array<f32, 4>;
    var inv_w: array<f32, 4>;
    for (var vi = 0u; vi < 4u; vi++) {
        let w = clip[vi].w;
        let iw = select(0.0, 1.0 / w, abs(w) > 1e-10);
        inv_w[vi] = iw;
        ndc_xy[vi] = clip[vi].xy * iw;
        ndc_z[vi] = clip[vi].z * iw;
    }

    let z_range = max(max(ndc_z[0], ndc_z[1]), max(ndc_z[2], ndc_z[3]))
                - min(min(ndc_z[0], ndc_z[1]), min(ndc_z[2], ndc_z[3]));
    if z_range < 1e-7 {
        for (var i = 0u; i < 5u; i++) { write_degenerate_vertex(v_base + i); }
        out_tet_data[tid] = vec4<f32>(0.0);
        return;
    }

    let ndc_min = min(min(ndc_xy[0], ndc_xy[1]), min(ndc_xy[2], ndc_xy[3]));
    let ndc_max = max(max(ndc_xy[0], ndc_xy[1]), max(ndc_xy[2], ndc_xy[3]));
    let ext_px = (ndc_max - ndc_min)
        * vec2<f32>(uniforms.screen_width, uniforms.screen_height) * 0.5;
    let coverage = min(ext_px.x * ext_px.y, 1.0);

    let w_min = min(min(clip[0].w, clip[1].w), min(clip[2].w, clip[3].w));
    let inv_w_min = select(0.0, 1.0 / w_min, w_min > 1e-10);
    let scale = array<f32, 4>(
        w_min * inv_w[0],
        w_min * inv_w[1],
        w_min * inv_w[2],
        w_min * inv_w[3],
    );

    let m = uniforms.tet_count;
    let m_out = arrayLength(&out_tet_data) / 2u;
    let tot01 = corner_radiance[2u * tet_id];
    let tag0 = tot01.y >> 16u;
    let ft_mask = tag0 & 0xfu;
    let ft_slot = ((tag0 >> 4u) & 0x3ffu) | ((tot01.w >> 16u) << 10u);

    let interior_vtx = classify_silhouette(ndc_xy);

    if interior_vtx < 4u {
        let face = TET_FACES[OPPOSITE_FACE[interior_vtx]];
        let si0 = face[0];
        let si1 = face[1];
        let si2 = face[2];
        let center = face[3];

        var bary = bary2d(ndc_xy[center], ndc_xy[si0], ndc_xy[si1], ndc_xy[si2]);
        bary = max(bary, vec3<f32>(0.0));
        bary /= max(bary.x + bary.y + bary.z, 1e-30);

        let z_face = bary.x * ndc_z[si0] + bary.y * ndc_z[si1] + bary.z * ndc_z[si2];
        let z_center = ndc_z[center];
        let front_is_face = z_face <= z_center;
        let z_front = min(z_face, z_center);
        let z_back = max(z_face, z_center);

        let front_mask = select(
            (1u << si0) | (1u << si1) | (1u << si2),
            1u << center,
            front_is_face,
        );

        if (ft_mask & front_mask) == 0u {
            // Untextured front-face fast path (~90% of visible tets).
            out_tet_data[tid] = vec4<f32>(inv_w_min, tet_density, coverage, bitcast<f32>(0x7f7fffffu));
            let tot23 = corner_radiance[2u * tet_id + 1u];
            let c_oz = array<vec3<f32>, 4>(
                unpack_corner(tot01.xy) * scale[0],
                unpack_corner(tot01.zw) * scale[1],
                unpack_corner(tot23.xy) * scale[2],
                unpack_corner(tot23.zw) * scale[3],
            );
            let c_face_oz = bary.x * c_oz[si0] + bary.y * c_oz[si1] + bary.z * c_oz[si2];
            let c_center_oz = c_oz[center];
            let c_front_oz = select(c_center_oz, c_face_oz, front_is_face);
            let c_back_oz = select(c_face_oz, c_center_oz, front_is_face);

            write_vertex_fast(v_base + 0u, ndc_xy[si0], ndc_z[si0], ndc_z[si0], c_oz[si0], c_oz[si0]);
            write_vertex_fast(v_base + 1u, ndc_xy[si1], ndc_z[si1], ndc_z[si1], c_oz[si1], c_oz[si1]);
            write_vertex_fast(v_base + 2u, ndc_xy[si2], ndc_z[si2], ndc_z[si2], c_oz[si2], c_oz[si2]);
            write_vertex_fast(v_base + 3u, ndc_xy[si0], ndc_z[si0], ndc_z[si0], c_oz[si0], c_oz[si0]);
            write_vertex_fast(v_base + 4u, ndc_xy[center], z_front, z_back, c_front_oz, c_back_oz);
            return;
        }

        // Textured front-face path.
        let opp0 = select(si2, center, front_is_face);
        let opp1 = select(si0, center, front_is_face);
        let opp2 = select(si1, center, front_is_face);
        let opp_packed = opp0 | (opp1 << 2u) | (opp2 << 4u) | (opp0 << 6u);
        out_tet_data[tid] = vec4<f32>(inv_w_min, tet_density, coverage, bitcast<f32>(tet_id));
        out_tet_data[m_out + tid] = bitcast<vec4<f32>>(vec4<u32>(opp_packed, 0u, 0u, 0u));

        let base = 2u * m + 4u * ft_slot;
        let d01 = corner_radiance[base];
        let d23 = corner_radiance[base + 1u];
        let s01 = corner_radiance[base + 2u];
        let s23 = corner_radiance[base + 3u];
        let d_oz = array<vec3<f32>, 4>(
            unpack_corner(d01.xy) * scale[0],
            unpack_corner(d01.zw) * scale[1],
            unpack_corner(d23.xy) * scale[2],
            unpack_corner(d23.zw) * scale[3],
        );
        let s_oz = array<vec3<f32>, 4>(
            unpack_corner(s01.xy) * scale[0],
            unpack_corner(s01.zw) * scale[1],
            unpack_corner(s23.xy) * scale[2],
            unpack_corner(s23.zw) * scale[3],
        );

        let d_face_oz = bary.x * d_oz[si0] + bary.y * d_oz[si1] + bary.z * d_oz[si2];
        let d_center_oz = d_oz[center];
        let s_face_oz = bary.x * s_oz[si0] + bary.y * s_oz[si1] + bary.z * s_oz[si2];
        let s_center_oz = s_oz[center];
        let d_front_oz = select(d_center_oz, d_face_oz, front_is_face);
        let d_back_oz = select(d_face_oz, d_center_oz, front_is_face);
        let s_front_oz = select(s_center_oz, s_face_oz, front_is_face);
        let s_back_oz = select(s_face_oz, s_center_oz, front_is_face);

        var b_center = vec4<f32>(0.0);
        if front_is_face {
            b_center[si0] = bary.x * scale[si0];
            b_center[si1] = bary.y * scale[si1];
            b_center[si2] = bary.z * scale[si2];
        } else {
            b_center[center] = scale[center];
        }

        let extra_base = 10u * m_out;
        let b0 = corner_b_oz(si0, scale[si0]);
        let b1 = corner_b_oz(si1, scale[si1]);
        let b2 = corner_b_oz(si2, scale[si2]);
        write_vertex_ft(v_base + 0u, extra_base, ndc_xy[si0], ndc_z[si0], ndc_z[si0], d_oz[si0], d_oz[si0], s_oz[si0], s_oz[si0], b0);
        write_vertex_ft(v_base + 1u, extra_base, ndc_xy[si1], ndc_z[si1], ndc_z[si1], d_oz[si1], d_oz[si1], s_oz[si1], s_oz[si1], b1);
        write_vertex_ft(v_base + 2u, extra_base, ndc_xy[si2], ndc_z[si2], ndc_z[si2], d_oz[si2], d_oz[si2], s_oz[si2], s_oz[si2], b2);
        write_vertex_ft(v_base + 3u, extra_base, ndc_xy[si0], ndc_z[si0], ndc_z[si0], d_oz[si0], d_oz[si0], s_oz[si0], s_oz[si0], b0);
        write_vertex_ft(v_base + 4u, extra_base, ndc_xy[center], z_front, z_back, d_front_oz, d_back_oz, s_front_oz, s_back_oz, b_center);
    } else {
        let crossing_edges = find_crossing_edges(ndc_xy);
        let ea = TET_EDGES[crossing_edges.x];
        let eb = TET_EDGES[crossing_edges.y];

        let ta = clamp(line_intersect_t(ndc_xy[ea.x], ndc_xy[ea.y], ndc_xy[eb.x], ndc_xy[eb.y]), 0.0, 1.0);
        let tb = clamp(line_intersect_t(ndc_xy[eb.x], ndc_xy[eb.y], ndc_xy[ea.x], ndc_xy[ea.y]), 0.0, 1.0);

        let center_xy = mix(ndc_xy[ea.x], ndc_xy[ea.y], ta);
        let z_a = mix(ndc_z[ea.x], ndc_z[ea.y], ta);
        let z_b = mix(ndc_z[eb.x], ndc_z[eb.y], tb);
        let front_is_a = z_a <= z_b;
        let z_front = min(z_a, z_b);
        let z_back = max(z_a, z_b);

        let front_mask = select(
            (1u << ea.x) | (1u << ea.y),
            (1u << eb.x) | (1u << eb.y),
            front_is_a,
        );

        let sv = array<u32, 4>(ea.x, eb.x, ea.y, eb.y);

        if (ft_mask & front_mask) == 0u {
            // Untextured front-face fast path (~90% of visible tets).
            out_tet_data[tid] = vec4<f32>(inv_w_min, tet_density, coverage, bitcast<f32>(0x7f7fffffu));
            let tot23 = corner_radiance[2u * tet_id + 1u];
            let c_oz = array<vec3<f32>, 4>(
                unpack_corner(tot01.xy) * scale[0],
                unpack_corner(tot01.zw) * scale[1],
                unpack_corner(tot23.xy) * scale[2],
                unpack_corner(tot23.zw) * scale[3],
            );
            let c_a_oz = mix(c_oz[ea.x], c_oz[ea.y], ta);
            let c_b_oz = mix(c_oz[eb.x], c_oz[eb.y], tb);
            let c_front_oz = select(c_b_oz, c_a_oz, front_is_a);
            let c_back_oz = select(c_a_oz, c_b_oz, front_is_a);

            for (var i = 0u; i < 4u; i++) {
                let vi = sv[i];
                write_vertex_fast(v_base + i, ndc_xy[vi], ndc_z[vi], ndc_z[vi], c_oz[vi], c_oz[vi]);
            }
            write_vertex_fast(v_base + 4u, center_xy, z_front, z_back, c_front_oz, c_back_oz);
            return;
        }

        // Textured front-face path.
        // Fan triangles: 0=(ea.x,eb.x,c), 1=(eb.x,ea.y,c), 2=(ea.y,eb.y,c), 3=(eb.y,ea.x,c).
        let opp0 = select(ea.y, eb.y, front_is_a);
        let opp1 = select(ea.x, eb.y, front_is_a);
        let opp2 = select(ea.x, eb.x, front_is_a);
        let opp3 = select(ea.y, eb.x, front_is_a);
        let opp_packed = opp0 | (opp1 << 2u) | (opp2 << 4u) | (opp3 << 6u);
        out_tet_data[tid] = vec4<f32>(inv_w_min, tet_density, coverage, bitcast<f32>(tet_id));
        out_tet_data[m_out + tid] = bitcast<vec4<f32>>(vec4<u32>(opp_packed, 0u, 0u, 0u));

        let base = 2u * m + 4u * ft_slot;
        let d01 = corner_radiance[base];
        let d23 = corner_radiance[base + 1u];
        let s01 = corner_radiance[base + 2u];
        let s23 = corner_radiance[base + 3u];
        let d_oz = array<vec3<f32>, 4>(
            unpack_corner(d01.xy) * scale[0],
            unpack_corner(d01.zw) * scale[1],
            unpack_corner(d23.xy) * scale[2],
            unpack_corner(d23.zw) * scale[3],
        );
        let s_oz = array<vec3<f32>, 4>(
            unpack_corner(s01.xy) * scale[0],
            unpack_corner(s01.zw) * scale[1],
            unpack_corner(s23.xy) * scale[2],
            unpack_corner(s23.zw) * scale[3],
        );

        let d_a_oz = mix(d_oz[ea.x], d_oz[ea.y], ta);
        let d_b_oz = mix(d_oz[eb.x], d_oz[eb.y], tb);
        let s_a_oz = mix(s_oz[ea.x], s_oz[ea.y], ta);
        let s_b_oz = mix(s_oz[eb.x], s_oz[eb.y], tb);
        let d_front_oz = select(d_b_oz, d_a_oz, front_is_a);
        let d_back_oz = select(d_a_oz, d_b_oz, front_is_a);
        let s_front_oz = select(s_b_oz, s_a_oz, front_is_a);
        let s_back_oz = select(s_a_oz, s_b_oz, front_is_a);

        var b_center = vec4<f32>(0.0);
        if front_is_a {
            b_center[ea.x] = (1.0 - ta) * scale[ea.x];
            b_center[ea.y] = ta * scale[ea.y];
        } else {
            b_center[eb.x] = (1.0 - tb) * scale[eb.x];
            b_center[eb.y] = tb * scale[eb.y];
        }

        let extra_base = 10u * m_out;
        for (var i = 0u; i < 4u; i++) {
            let vi = sv[i];
            write_vertex_ft(v_base + i, extra_base, ndc_xy[vi], ndc_z[vi], ndc_z[vi], d_oz[vi], d_oz[vi], s_oz[vi], s_oz[vi], corner_b_oz(vi, scale[vi]));
        }
        write_vertex_ft(v_base + 4u, extra_base, center_xy, z_front, z_back, d_front_oz, d_back_oz, s_front_oz, s_back_oz, b_center);
    }
}
