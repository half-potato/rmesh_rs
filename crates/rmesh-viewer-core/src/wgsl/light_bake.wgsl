// Shared-vertex incident lighting, combined into per-cell radiance for rendering.
// Supports configurable optimization ladder (fast 3-vert carry-over walk, cone/N.L cull,
// per-light dirty mask, view-first active vertex set, 2-pass adaptive penumbra refinement,
// eroded opaque-shell early-kill, and near-exact / far-3D-density-grid handoff).
struct Light { position: vec4f, color: vec4f, direction: vec4f }
struct Params {
    // Prefix (800 bytes) matches BakeSnapshot in energy_vertex.wgsl & energy_interval_ft.wgsl.
    offset: u32,
    count: u32,
    lights: u32,
    tet_count: u32,
    control: vec4u, // [eps_bits, max_steps, energy_flag, tau_cutoff_bits]
    lamps: array<Light, 16>,
    // Baker-only extensions:
    // opt0: [flags, nl_margin_bits, dirty_mask, adaptive_stride]
    //   flags: bit 0=fast_walk, bit 1=cull_cone, bit 2=shell_kill, bit 3=far_grid, bit 4=use_active_meta
    // opt1: [adaptive_pass (0=off,1=coarse,2=refine), adaptive_eps_bits, near_steps, unused]
    opt0: vec4u,
    opt1: vec4u,
    grid_min_cell: vec4f, // xyz=grid_min, w=voxel_size
    grid_max_inv: vec4f,  // xyz=inv_extent (1/(max-min)), w=f32(grid_dim)
}
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> vertices: array<f32>;
@group(0) @binding(2) var<storage, read> indices: array<vec4u>;
@group(0) @binding(3) var<storage, read> density: array<f32>;
@group(0) @binding(4) var<storage, read> neighbors: array<vec4i>;
@group(0) @binding(5) var<storage, read> albedo: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> irradiance: array<vec4f>;
@group(0) @binding(7) var<storage, read_write> radiance: array<f32>;
@group(0) @binding(8) var<storage, read> normals: array<f32>;
@group(0) @binding(9) var<storage, read> vertex_meta: array<vec4u>;
@group(0) @binding(11) var density_grid: texture_3d<f32>;
@group(0) @binding(12) var density_sampler: sampler;

// Any-hit front-face entry test against the eroded opaque density shell BVH.
fn shell_any_hit(o:vec3f, d:vec3f, t_min:f32, far:f32) -> bool {
    let n_nodes = shadow_geometry[0].z;
    if (n_nodes == 0u || far <= t_min) { return false; }
    let inv_d = safe_inv_dir(d);
    var node = shell_node(0u);
    if (box_entry(o, inv_d, node.lo, node.hi, far) > far) { return false; }
    var stack_idx: array<u32, 64>;
    var sp = 0u;
    loop {
        if (node.left < 0) {
            let begin = u32(-node.left - 1);
            let count = u32(node.right);
            for (var i = 0u; i < count; i++) {
                let packed = shell_face(begin + i);
                let cell = packed >> 2u;
                let f = FACES[packed & 3u];
                let ids = indices[cell];
                let a = vertex(ids[f.x]);
                let b = vertex(ids[f.y]);
                let c = vertex(ids[f.z]);
                let t = triangle(o, d, a, b, c);
                if (t >= t_min && t < far) {
                    // Only kill when ENTERING the eroded opaque core (outward normal opposes d),
                    // so rays starting inside/on a thin opaque feature exiting outward are never killed.
                    var n = cross(b - a, c - a);
                    let opp = vertex(ids[f.w]);
                    if (dot(n, opp - a) > 0.0) { n = -n; }
                    if (dot(n, d) < 0.0) { return true; }
                }
            }
        } else {
            let nl = shell_node(u32(node.left));
            let nr = shell_node(u32(node.right));
            let tl = box_entry(o, inv_d, nl.lo, nl.hi, far);
            let tr = box_entry(o, inv_d, nr.lo, nr.hi, far);
            let hit_l = tl <= far;
            let hit_r = tr <= far;
            if (hit_l && hit_r) {
                if (sp < 64u) {
                    stack_idx[sp] = u32(node.right);
                    sp += 1u;
                }
                node = nl;
                continue;
            } else if (hit_l) {
                node = nl;
                continue;
            } else if (hit_r) {
                node = nr;
                continue;
            }
        }
        if (sp == 0u) { break; }
        sp -= 1u;
        node = shell_node(stack_idx[sp]);
    }
    return false;
}

// Smooth far-field volumetric raymarch through the 3D density volume (mip 0 = mean density,
// mip 2 = 4x4x4 max density for empty-space skipping).
fn march_far_grid(p:vec3f, d:vec3f, t_start:f32, far:f32, tau_in:f32, cutoff:f32) -> f32 {
    let g_min = params.grid_min_cell.xyz;
    let voxel = params.grid_min_cell.w;
    let inv_ext = params.grid_max_inv.xyz;
    let dim = params.grid_max_inv.w;
    if (voxel <= 0.0 || dim <= 1.0) { return exp(-tau_in); }
    let g_max = g_min + 1.0 / inv_ext;
    let inv_d = safe_inv_dir(d);
    let t0v = (g_min - p) * inv_d;
    let t1v = (g_max - p) * inv_d;
    let tmin = min(t0v, t1v);
    let tmax = max(t0v, t1v);
    let t_enter = max(max(tmin.x, tmin.y), max(tmin.z, t_start));
    let t_exit = min(min(tmax.x, tmax.y), min(tmax.z, far));
    if (t_enter >= t_exit) { return exp(-tau_in); }

    var tau = tau_in;
    var t = t_enter;
    let coarse_dim = max(i32(dim) >> 2, 1);
    let max_coord = vec3i(coarse_dim - 1);
    let fine_dt = voxel * 1.25;
    let coarse_dt = voxel * 3.5;
    for (var it = 0u; it < 256u; it++) {
        if (t >= t_exit || tau >= cutoff) { break; }
        let pos = p + d * (t + 0.5 * fine_dt);
        let uvw = (pos - g_min) * inv_ext;
        let ccoord = clamp(vec3i(floor(uvw * f32(coarse_dim))), vec3i(0), max_coord);
        let max_rho = textureLoad(density_grid, ccoord, 2).r;
        if (max_rho <= 1e-4) {
            t += coarse_dt;
        } else {
            let dt = min(fine_dt, t_exit - t);
            let mid_uvw = ((p + d * (t + 0.5 * dt)) - g_min) * inv_ext;
            let rho = max(textureSampleLevel(density_grid, density_sampler, mid_uvw, 0.0).r, 0.0);
            tau += rho * dt;
            t += dt;
        }
    }
    return exp(-tau);
}

// Fast exact tet-walker with 3-vertex register carry-over across shared faces + optional
// eroded opaque-shell early-kill + optional near-exact / far-3D-grid handoff.
fn visibility_opt(p:vec3f, d:vec3f, far:f32, cell:i32) -> f32 {
    let flags = params.opt0.x;
    if ((flags & 4u) != 0u) {
        let bias = max(shadow_epsilon() * 200.0, 0.002);
        if (shell_any_hit(p, d, bias, far)) { return 0.0; }
    }
    if ((flags & 1u) == 0u && (flags & 8u) == 0u) {
        return visibility(p, d, far, cell);
    }
    var t = 0.0;
    var tau = 0.0;
    var current = cell;
    let cutoff = shadow_cutoff();
    let limit = shadow_limit();
    let use_far_grid = (flags & 8u) != 0u;
    let soft_limit = (flags & 32u) != 0u;
    let walk_limit = select(limit, min(limit, params.opt1.z), use_far_grid);
    let active_n = active_tet_count();
    var have_cache = false;
    var c_ids = vec4u(0xffffffffu);
    var cv0 = vec3f(0.0);
    var cv1 = vec3f(0.0);
    var cv2 = vec3f(0.0);
    var cv3 = vec3f(0.0);
    for (var step = 0u; step < walk_limit; step++) {
        if (current >= 0) {
            let ucur = u32(current);
            let nids = indices[ucur];
            var v0: vec3f; var v1: vec3f; var v2: vec3f; var v3: vec3f;
            if (have_cache) {
                v0 = load_cached_v(nids.x, c_ids, cv0, cv1, cv2, cv3);
                v1 = load_cached_v(nids.y, c_ids, cv0, cv1, cv2, cv3);
                v2 = load_cached_v(nids.z, c_ids, cv0, cv1, cv2, cv3);
                v3 = load_cached_v(nids.w, c_ids, cv0, cv1, cv2, cv3);
            } else {
                v0 = vertex(nids.x);
                v1 = vertex(nids.y);
                v2 = vertex(nids.z);
                v3 = vertex(nids.w);
            }
            c_ids = nids; cv0 = v0; cv1 = v1; cv2 = v2; cv3 = v3; have_cache = true;
            let e1 = v1 - v0;
            let e2 = v2 - v0;
            let e3 = v3 - v0;
            let nn0 = cross(e2, e1);
            let s = select(1.0, -1.0, dot(nn0, e3) > 0.0);
            let n0 = nn0 * s;
            let n2 = cross(e3, e2) * s;
            let n3 = cross(e1, e3) * s;
            let n1 = -(n0 + n2 + n3);
            let vo = v0 - p;
            let den0 = dot(n0, d);
            let den1 = dot(n1, d);
            let den2 = dot(n2, d);
            let den3 = dot(n3, d);
            var best = 1e30;
            var face = -1;
            if (den0 > 0.0) { let t0 = dot(n0, vo) / den0; if (t0 < best) { best = t0; face = 0; } }
            if (den1 > 0.0) { let t1 = dot(n1, v1 - p) / den1; if (t1 < best) { best = t1; face = 1; } }
            if (den2 > 0.0) { let t2 = dot(n2, vo) / den2; if (t2 < best) { best = t2; face = 2; } }
            if (den3 > 0.0) { let t3 = dot(n3, vo) / den3; if (t3 < best) { best = t3; face = 3; } }
            if (face >= 0) {
                let end = max(t, min(best, far));
                if (ucur < active_n) { tau += max(density[ucur], 0.0) * (end - t); }
                t = end;
                if (t >= far || tau >= cutoff) { return exp(-tau); }
                current = neighbors[ucur][u32(face)];
                if (current < 0) { have_cache = false; }
                continue;
            }
        }
        have_cache = false;
        let seg = segment(p, d, t, far, -1);
        if (!seg.hit) { return exp(-tau); }
        if (seg.cell >= 0 && u32(seg.cell) < active_n) { tau += max(density[u32(seg.cell)], 0.0) * (seg.end - t); }
        t = seg.end;
        current = seg.next;
        if (t >= far || tau >= cutoff) { return exp(-tau); }
    }
    if (use_far_grid && t < far && tau < cutoff) {
        return march_far_grid(p, d, t + params.grid_min_cell.w, far, tau, cutoff);
    }
    return select(0.0, exp(-tau), t >= far || soft_limit);
}

fn read_meta(work:u32) -> vec4u {
    let use_active = (params.opt0.x & 16u) != 0u;
    return vertex_meta[work + select(0u, 1u, use_active)];
}

fn effective_count() -> u32 {
    let use_active = (params.opt0.x & 16u) != 0u;
    return select(params.count, vertex_meta[0].x, use_active);
}

@compute @workgroup_size(64)
fn bake(@builtin(global_invocation_id) id:vec3u) {
    let flags = params.opt0.x;
    let total = effective_count();
    let stride = max(params.opt0.w, 1u);
    let adaptive_pass = params.opt1.x;
    let tid = id.x + id.y * 65535u * 64u;
    var work = params.offset + tid;
    if (adaptive_pass == 1u) {
        work = params.offset + tid * stride;
    } else if (adaptive_pass == 2u) {
        if ((work % stride) == 0u) { return; }
    }
    if (work >= total) { return; }

    let sample_meta = read_meta(work);
    let i = sample_meta.z;
    let cell = sample_meta.x;
    if (cell == 0xffffffffu) {
        if (params.control.z == 1u) {
            let blocks = (params.lights + 3u) >> 2u;
            for (var b = 0u; b < blocks; b++) { irradiance[4u * i + b] = vec4f(0.0); }
        } else {
            irradiance[i] = vec4f(0.0);
        }
        return;
    }

    let v = tet(cell);
    let center = (v[0] + v[1] + v[2] + v[3]) * 0.25;
    // A tiny relative inset makes the starting cell unambiguous at shared
    // vertices. Unlike a receiver-depth bias it shrinks with the cell size.
    let v_pos = vertex(i);
    let p_base = mix(v_pos, center, 0.0001);

    if (params.control.z == 1u) {
        // No material response, intensity, or distance attenuation in this cache.
        let blocks = (params.lights + 3u) >> 2u;
        let dirty_mask = select(0xffffu, params.opt0.z, params.opt0.z != 0u);
        let cull_cone = (flags & 2u) != 0u;
        let nl_margin = bitcast<f32>(params.opt0.y);
        let do_nl_cull = nl_margin > -1.5;
        var n_unit = vec3f(0.0);
        var has_n = false;
        let raw_n_e = -normal(i);
        let n2_e = dot(raw_n_e, raw_n_e);
        if (n2_e > 1e-12) {
            n_unit = raw_n_e * inverseSqrt(n2_e);
            has_n = true;
        }
        // Exit local volumetric surface slab along the outward normal into free air (matching
        // bake_sky_visibility) so back/mid-slab vertices on foliage, grass, and bumpy surfaces
        // do not self-shadow into dark origami facets under direct lights / flashlights.
        var p = p_base;
        var start_cell = i32(cell);
        if (has_n) {
            let local_len = max(
                max(length(v[0] - v_pos), length(v[1] - v_pos)),
                max(length(v[2] - v_pos), length(v[3] - v_pos)),
            );
            let max_push = clamp(local_len * 0.75, 0.002, 0.06);
            let air_clear = clamp(local_len * 0.15, 0.0005, 0.012);
            let active_n = active_tet_count();
            var t_push = 0.0;
            var air_dist = 0.0;
            var exit_t = 0.0;
            var exit_cell = start_cell;
            var push_cell = start_cell;
            for (var ps = 0u; ps < 12u; ps++) {
                let seg = segment(p_base, n_unit, t_push, max_push, push_cell);
                let dt = max(seg.end - t_push, 0.0);
                let rho = select(0.0, max(density[u32(seg.cell)], 0.0), seg.cell >= 0 && u32(seg.cell) < active_n);
                if (rho < 1.5) {
                    let need = max(air_clear - air_dist, 0.0);
                    if (dt >= need) {
                        exit_t = t_push + need;
                        exit_cell = seg.cell;
                        break;
                    }
                    air_dist += dt;
                    exit_t = seg.end;
                    exit_cell = seg.cell;
                } else {
                    air_dist = 0.0;
                    exit_t = seg.end;
                    exit_cell = seg.next;
                }
                if (!seg.hit || seg.end >= max_push) { break; }
                t_push = seg.end;
                push_cell = seg.next;
            }
            p = p_base + n_unit * exit_t;
            start_cell = exit_cell;
        }
        // Adaptive refinement pass 2: check coarse representative neighbors in Morton order.
        let eps = bitcast<f32>(params.opt1.y);
        let block_id = work / stride;
        let max_block = (total - 1u) / stride;
        var rep_i0 = 0u;
        var rep_i1 = 0u;
        var rep_i2 = 0u;
        if (adaptive_pass == 2u) {
            let b0 = select(0u, block_id - 1u, block_id > 0u);
            let b1 = block_id;
            let b2 = min(block_id + 1u, max_block);
            rep_i0 = read_meta(b0 * stride).z;
            rep_i1 = read_meta(b1 * stride).z;
            rep_i2 = read_meta(b2 * stride).z;
        }

        for (var block = 0u; block < blocks; block++) {
            var values = irradiance[4u * i + block];
            var r0 = vec4f(0.0);
            var r1 = vec4f(0.0);
            var r2 = vec4f(0.0);
            if (adaptive_pass == 2u) {
                r0 = irradiance[4u * rep_i0 + block];
                r1 = irradiance[4u * rep_i1 + block];
                r2 = irradiance[4u * rep_i2 + block];
            }
            for (var lane = 0u; lane < 4u; lane++) {
                let li = block * 4u + lane;
                if (li >= params.lights) {
                    values[lane] = 0.0;
                    continue;
                }
                if (((dirty_mask >> li) & 1u) == 0u) {
                    continue;
                }
                let lamp = params.lamps[li];
                let delta = lamp.position.xyz - p;
                let d = length(delta);
                let l = delta / max(d, 1e-8);
                if (cull_cone && lamp.position.w > 0.5) {
                    if (dot(-l, lamp.direction.xyz) <= lamp.direction.w) {
                        values[lane] = select(0.0, -1.0, adaptive_pass == 1u);
                        continue;
                    }
                }
                if (do_nl_cull && has_n && dot(n_unit, l) < nl_margin) {
                    values[lane] = select(0.0, -1.0, adaptive_pass == 1u);
                    continue;
                }
                if (adaptive_pass == 2u) {
                    let t0 = r0[lane];
                    let t1 = r1[lane];
                    let t2 = r2[lane];
                    let lo_t = min(t0, min(t1, t2));
                    let hi_t = max(t0, max(t1, t2));
                    // Only skip tracing when all 3 surrounding reps are valid (>= 0), agree within eps,
                    // and lie in a uniformly lit or uniformly shadowed region.
                    if (lo_t >= 0.0 && (hi_t - lo_t) <= eps && (lo_t >= 1.0 - eps || hi_t <= eps)) {
                        values[lane] = t1;
                        continue;
                    }
                }
                values[lane] = visibility_opt(p, l, d, start_cell);
            }
            irradiance[4u * i + block] = values;
        }
        return;
    }

    let p = p_base;

    let raw_n = -normal(i);
    let roughness = bitcast<f32>(sample_meta.y);
    var incoming = vec3f(0.0);
    for (var li = 0u; li < params.lights; li++) {
        let light = params.lamps[li];
        let delta = light.position.xyz - p;
        let d = max(length(delta), 0.01);
        let l = delta / d;
        var emission = 1.0;
        if (light.position.w > 0.5) {
            emission = smoothstep(light.direction.w, min(1.0, light.direction.w + 0.1), dot(-l, light.direction.xyz));
        }
        if (emission == 0.0) { continue; }
        var sigma = 1.0;
        if (dot(raw_n, raw_n) > 1e-12) {
            let cosine = clamp(dot(normalize(raw_n), l), -1.0, 1.0);
            let a = roughness * roughness;
            sigma = sqrt(max(cosine * cosine + a * a * (1.0 - cosine * cosine), 1e-8));
            if (cosine < 0.0) { sigma *= a; }
        }
        let transport = visibility_opt(p, l, d, i32(cell)) * emission * sigma / (d * d + 0.04);
        if (params.lights == 1u) { incoming = vec3f(transport); }
        else { incoming += light.color.rgb * light.color.w * transport; }
    }
    irradiance[i] = vec4f(incoming, 1.0);
}

@compute @workgroup_size(64)
fn combine(@builtin(global_invocation_id) id:vec3u) {
    let i = id.x + id.y * 65535u * 64u;
    if (i >= params.tet_count) { return; }
    let ids = indices[i];
    var incoming = (irradiance[ids.x].rgb + irradiance[ids.y].rgb + irradiance[ids.z].rgb + irradiance[ids.w].rgb) * 0.25;
    if (params.lights == 1u) { incoming *= params.lamps[0].color.rgb * params.lamps[0].color.w; }
    let result = albedo[i].rgb * incoming;
    radiance[3u * i] = result.r; radiance[3u * i + 1u] = result.g; radiance[3u * i + 2u] = result.b;
}
