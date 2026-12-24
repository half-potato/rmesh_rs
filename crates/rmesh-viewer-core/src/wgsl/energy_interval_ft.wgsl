// Energy interval shading with sparse entry-face linear albedo textures +
// selective single-RT forward Phong + zero-MRT per-pixel HDRI specular on textured,
// curved, or glossy surface tets.
//
// Zero MRTs, zero extra render targets, zero extra storage buffers:
//   - Untextured low-curvature matte tets: dense 2-vec4 vertex read, zero @group(1) reads,
//     zero fragment storage loads, zero specular math (pure Gouraud fast path).
//   - Textured, curved, or glossy surface tets: interpolates vertex normals, sky_vis, and
//     light visibilities (0..3) via perspective-correct barycentrics and evaluates per-pixel
//     direct GGX (1..4 lights) + per-pixel 8-mip prefiltered HDRI specular into the single
//     HDR render target.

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

struct Lamp { position: vec4<f32>, color: vec4<f32>, direction: vec4<f32> };
struct BakeSnapshot { offset: u32, count: u32, lights: u32, tet_count: u32, control: vec4<u32>, lamps: array<Lamp, 16> };
struct Material { albedo: vec3<f32>, roughness: f32, f0: vec3<f32>, retro: f32 };
struct EnvUniform { params0: vec4<f32>, params1: vec4<f32> };

@group(0) @binding(0) var<storage, read> uniforms: Uniforms;
@group(0) @binding(1) var<storage, read> verts: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> tet_data: array<vec4<f32>>;

// Group 1: entry-face texture atlas + selective forward Phong + HDRI environment cubemap.
// Storage buffers per stage: vertex = 3 + 5 = 8 <= 8; fragment = 1 + 4 = 5 <= 8.
@group(1) @binding(0) var<storage, read> ft_face_packed: array<vec4<u32>>;
@group(1) @binding(1) var<storage, read> ft_charts: array<vec2<u32>>;
@group(1) @binding(2) var<storage, read> ft_albedo: array<u32>;
@group(1) @binding(3) var<uniform> ft_info: vec4<u32>; // .x=fallback_offset, .y=has_ft_mat, .z=has_ft_norm, .w=retro_cubic
@group(1) @binding(4) var<storage, read> tet_indices: array<vec4<u32>>;
@group(1) @binding(5) var<storage, read> vertex_phong: array<vec4<u32>>;
@group(1) @binding(6) var<storage, read> cell_materials: array<vec4<u32>>;
@group(1) @binding(7) var<uniform> snapshot: BakeSnapshot;
@group(1) @binding(10) var env_cube: texture_cube<f32>;
@group(1) @binding(11) var env_sampler: sampler;
@group(1) @binding(12) var<uniform> env_params: EnvUniform;
@group(1) @binding(13) var<storage, read> ft_material: array<u32>;
@group(1) @binding(14) var<storage, read> ft_normal: array<u32>;
@group(1) @binding(15) var env_irradiance: texture_cube<f32>;

struct CharShadowUniform {
    shadow_vp: mat4x4<f32>,
    params: vec4<f32>,   // (strength, bias, texel_size, enabled)
    contact: vec4<f32>,  // (feet_x, feet_y, feet_z, contact_radius)
    extra: vec4<f32>,    // (contact_strength, light_is_spot, pcf_radius_texels, sky_tint)
};

// Group 2: optional real-time character shadow map (0 storage buffers).
@group(2) @binding(0) var<uniform> char_shadow: CharShadowUniform;
@group(2) @binding(1) var char_shadow_tex: texture_depth_2d;
@group(2) @binding(2) var char_shadow_sampler: sampler_comparison;

fn eval_char_shadow(p: vec3<f32>) -> vec2<f32> {
    if (char_shadow.params.w < 0.5) {
        return vec2<f32>(0.0);
    }
    var cast_occ = 0.0;
    let clip = char_shadow.shadow_vp * vec4<f32>(p, 1.0);
    if (clip.w > 1e-4) {
        let ndc = clip.xyz / clip.w;
        let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        if (uv.x > 0.01 && uv.x < 0.99 && uv.y > 0.01 && uv.y < 0.99 && ndc.z > 0.0 && ndc.z < 1.0) {
            let z_cmp = ndc.z - char_shadow.params.y;
            let r = char_shadow.params.z * max(char_shadow.extra.z, 0.5);
            var vis = 0.0;
            vis += textureSampleCompareLevel(char_shadow_tex, char_shadow_sampler, uv + vec2<f32>(-r, -r), z_cmp);
            vis += textureSampleCompareLevel(char_shadow_tex, char_shadow_sampler, uv + vec2<f32>(0.0, -r), z_cmp);
            vis += textureSampleCompareLevel(char_shadow_tex, char_shadow_sampler, uv + vec2<f32>(r, -r), z_cmp);
            vis += textureSampleCompareLevel(char_shadow_tex, char_shadow_sampler, uv + vec2<f32>(-r, 0.0), z_cmp);
            vis += textureSampleCompareLevel(char_shadow_tex, char_shadow_sampler, uv, z_cmp);
            vis += textureSampleCompareLevel(char_shadow_tex, char_shadow_sampler, uv + vec2<f32>(r, 0.0), z_cmp);
            vis += textureSampleCompareLevel(char_shadow_tex, char_shadow_sampler, uv + vec2<f32>(-r, r), z_cmp);
            vis += textureSampleCompareLevel(char_shadow_tex, char_shadow_sampler, uv + vec2<f32>(0.0, r), z_cmp);
            vis += textureSampleCompareLevel(char_shadow_tex, char_shadow_sampler, uv + vec2<f32>(r, r), z_cmp);
            vis /= 9.0;
            let edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
            let fade = smoothstep(0.01, 0.07, edge);
            cast_occ = (1.0 - vis) * fade;
        }
    }
    var contact_occ = 0.0;
    let c_rad = max(char_shadow.contact.w, 1e-4);
    let c_str = char_shadow.extra.x;
    if (c_str > 0.001) {
        let d = p - char_shadow.contact.xyz;
        let r2 = dot(d.xy, d.xy) / (c_rad * c_rad);
        let z2 = (d.z * d.z) / ((0.35 * c_rad) * (0.35 * c_rad));
        contact_occ = exp(-(r2 + z2)) * c_str;
    }
    return vec2<f32>(cast_occ, contact_occ);
}

fn char_shadow_tint(occ: f32, strength: f32, sky_tint: f32) -> vec3<f32> {
    let s = clamp(occ * strength, 0.0, 0.96);
    return vec3<f32>(1.0 - s, 1.0 - s * (1.0 - 0.04 * sky_tint), 1.0 - s * (1.0 - 0.12 * sky_tint));
}

fn unpack_dn_ft(u: u32) -> vec3<f32> {
    return vec3<f32>(
        (f32(u & 0xffu) - 128.0) / 127.0,
        (f32((u >> 8u) & 0xffu) - 128.0) / 127.0,
        (f32((u >> 16u) & 0xffu) - 128.0) / 127.0,
    );
}

fn unpack_material_ft(packed: vec4<u32>) -> Material {
    let a = unpack2x16unorm(packed.x);
    let b = unpack2x16unorm(packed.y);
    let c = unpack2x16unorm(packed.z);
    let d = unpack2x16unorm(packed.w);
    return Material(vec3<f32>(a.x, a.y, b.x), b.y, vec3<f32>(c.x, c.y, d.x), d.y);
}

fn unpack_vphong_n(p: vec4<u32>) -> vec4<f32> {
    let xy = unpack2x16float(p.x);
    let zw = unpack2x16float(p.y);
    return vec4<f32>(xy.x, xy.y, zw.x, zw.y);
}

fn unpack_vphong_vis(p: vec4<u32>) -> vec4<f32> {
    let xy = unpack2x16float(p.z);
    let zw = unpack2x16float(p.w);
    return vec4<f32>(xy.x, xy.y, zw.x, zw.y);
}

fn rotate_yaw_z_ft(d: vec3<f32>, cs: vec2<f32>) -> vec3<f32> {
    return vec3<f32>(d.x * cs.x - d.y * cs.y, d.x * cs.y + d.y * cs.x, d.z);
}

struct EnergyIntervalFtVsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) inv_z_back: f32,
    // Pack b_oz[0..3] into the .w lanes of the 4 Color4 varyings.
    @location(1) d_front_b0: Color4,
    @location(2) d_back_b1: Color4,
    @location(3) s_front_b2: Color4,
    @location(4) s_back_b3: Color4,
    // (inv_w_min, density, coverage)
    @location(5) @interpolate(flat) params: vec3<f32>,
    // chart_info.x == 0xffffffffu: untextured low-curvature matte tet (Gouraud fast path)
    // chart_info.x == 0xfffffffeu: constant/fallback rgb8 pre-fetched into chart_info.y
    // else: chart_info.x = site offset, chart_info.y = n | (c0<<16) | (c1<<18) | (c2<<20)
    @location(6) @interpolate(flat) chart_info: vec2<u32>,
    // Perspective-weighted interpolated (nx, ny, nz, sky_vis) at the front entry point.
    @location(7) n_sky: Color4,
    @location(8) @interpolate(flat) tet_id: u32,
    // Perspective-weighted interpolated light visibilities (vis0, vis1, vis2, vis3).
    @location(9) vis03: Color4,
};

@vertex
fn vs_energy(@builtin(vertex_index) vid: u32) -> EnergyIntervalFtVsOut {
    let tet = vid / 5u;
    let local_v = vid - tet * 5u;
    let pos_depth = verts[vid * 2u + 0u];
    let packed_d = bitcast<vec4<u32>>(verts[vid * 2u + 1u]);
    let td = tet_data[tet];
    let tet_id = bitcast<u32>(td.w);

    let d0 = unpack2x16float(packed_d.x);
    let d1 = unpack2x16float(packed_d.y);
    let d2 = unpack2x16float(packed_d.z);

    let inv_near = 1.0 / uniforms.near_plane;
    let inv_far = 1.0 / uniforms.far_plane;

    var out: EnergyIntervalFtVsOut;
    out.position = vec4<f32>(pos_depth.xy, pos_depth.z, 1.0);
    out.inv_z_back = fma(pos_depth.w, inv_far - inv_near, inv_near);
    out.params = td.xyz;
    out.tet_id = tet_id;

    if (tet_id == 0x7f7fffffu) {
        out.d_front_b0 = Color4(vec4<f32>(d0.x, d0.y, d1.x, 0.0));
        out.d_back_b1 = Color4(vec4<f32>(d1.y, d2.x, d2.y, 0.0));
        out.s_front_b2 = Color4(0.0);
        out.s_back_b3 = Color4(0.0);
        out.chart_info = vec2<u32>(0xffffffffu, 0u);
        out.n_sky = Color4(0.0);
        out.vis03 = Color4(0.0);
        return out;
    }

    let m_out = arrayLength(&tet_data) / 2u;
    let packed_s = bitcast<vec4<u32>>(verts[10u * m_out + vid]);
    let s0 = unpack2x16float(packed_s.x);
    let s1 = unpack2x16float(packed_s.y);
    let s2 = unpack2x16float(packed_s.z);
    let b01 = unpack2x16unorm(packed_d.w);
    let b23 = unpack2x16unorm(packed_s.w);

    out.d_front_b0 = Color4(vec4<f32>(d0.x, d0.y, d1.x, b01.x));
    out.d_back_b1 = Color4(vec4<f32>(d1.y, d2.x, d2.y, b01.y));
    out.s_front_b2 = Color4(vec4<f32>(s0.x, s0.y, s1.x, b23.x));
    out.s_back_b3 = Color4(vec4<f32>(s1.y, s2.x, s2.y, b23.y));

    let ids = tet_indices[tet_id];
    let vp0 = vertex_phong[ids.x];
    let vp1 = vertex_phong[ids.y];
    let vp2 = vertex_phong[ids.z];
    let vp3 = vertex_phong[ids.w];
    out.n_sky = Color4(
        unpack_vphong_n(vp0) * b01.x
        + unpack_vphong_n(vp1) * b01.y
        + unpack_vphong_n(vp2) * b23.x
        + unpack_vphong_n(vp3) * b23.y
    );
    out.vis03 = Color4(
        unpack_vphong_vis(vp0) * b01.x
        + unpack_vphong_vis(vp1) * b01.y
        + unpack_vphong_vis(vp2) * b23.x
        + unpack_vphong_vis(vp3) * b23.y
    );

    // Only fan corners 0..3 are provoking vertices of triangles 0..3.
    if (local_v < 4u) {
        let opp_packed = bitcast<u32>(tet_data[m_out + tet].x);
        let opp = (opp_packed >> (local_v * 2u)) & 3u;
        let pf = ft_face_packed[tet_id][opp];
        if (pf == 0xffffffffu) {
            out.chart_info = vec2<u32>(0xfffffffeu, ft_albedo[ft_info.x + tet_id]);
        } else {
            let chart_id = pf & 0x03ffffffu;
            let perm = pf >> 26u;
            let ch = ft_charts[chart_id];
            if (ch.y <= 1u && ft_info.y == 0u && ft_info.z == 0u) {
                out.chart_info = vec2<u32>(0xfffffffeu, ft_albedo[ch.x]);
            } else {
                out.chart_info = vec2<u32>(ch.x, (ch.y & 0xffffu) | (perm << 16u));
            }
        }
    } else {
        out.chart_info = vec2<u32>(0xffffffffu, 0u);
    }
    return out;
}

fn phi_from_alpha(x: f32, alpha: f32) -> f32 {
    if (x < 0.02) {
        return 1.0 + x * (-0.5 + x * (1.0 / 6.0 + x * (-1.0 / 24.0)));
    }
    return alpha / x;
}

@fragment
fn main_color_only(in: EnergyIntervalFtVsOut) -> @location(0) vec4<f32> {
    let inv_near = 1.0 / uniforms.near_plane;
    let inv_far = 1.0 / uniforms.far_plane;

    let z_f_raw = 1.0 / fma(in.position.z, inv_far - inv_near, inv_near);
    let z_b = 1.0 / max(in.inv_z_back, inv_far);

    let ray_xy = (in.position.xy - uniforms.intrinsics.zw) / uniforms.intrinsics.xy;
    let ray_scale = sqrt(dot(ray_xy, ray_xy) + 1.0);

    var z_f = z_f_raw;
    let sf_f = ScalarF(z_f_raw * in.params.x);
    let sf_b = ScalarF(z_b * in.params.x);
    var d_front = in.d_front_b0.xyz * sf_f;
    let d_back = in.d_back_b1.xyz * sf_b;

    var min_t_frac = ScalarF(0.0);
    var clipped = false;
    if (uniforms.min_t > 0.0 && z_f < uniforms.min_t) {
        let start = min(z_b, max(z_f, uniforms.min_t / ray_scale));
        if (start > z_f) {
            min_t_frac = ScalarF(clamp((start - z_f) / max(z_b - z_f, 1e-20), 0.0, 1.0));
            d_front = mix(d_front, d_back, min_t_frac);
            z_f = start;
            clipped = true;
        }
    }

    let dist = max(z_b - z_f, 0.0) * ray_scale;
    let od = min(in.params.y * dist, 88.0);
    if (od <= 0.0) {
        return vec4<f32>(0.0);
    }
    let alpha_t = exp(-od);
    let alpha = 1.0 - alpha_t;

    let phi_val = phi_from_alpha(od, alpha);
    let w0 = ScalarF(phi_val - alpha_t);
    let w1 = ScalarF(1.0 - phi_val);
    let diff_int = max(d_back * w0 + d_front * w1, Color3(0.0));

    // Fast path 1: untextured low-curvature matte tet — zero storage loads, pure Gouraud.
    if (in.chart_info.x == 0xffffffffu) {
        var rgb_fast = vec3<f32>(diff_int);
        if (char_shadow.params.w > 0.5) {
            let c2w_f = mat3x3<f32>(uniforms.c2w_col0.xyz, uniforms.c2w_col1.xyz, uniforms.c2w_col2.xyz);
            let p_f = uniforms.cam_pos_pad.xyz + (c2w_f * vec3<f32>(ray_xy, 1.0)) * z_f;
            let occ_f = eval_char_shadow(p_f);
            let tint_f = char_shadow_tint(occ_f.x, char_shadow.params.x, char_shadow.extra.w);
            rgb_fast *= tint_f * (1.0 - occ_f.y);
        }
        return vec4<f32>(rgb_fast, alpha) * in.params.z;
    }

    var s_front = in.s_front_b2.xyz * sf_f;
    let s_back = in.s_back_b3.xyz * sf_b;
    if (clipped) {
        s_front = mix(s_front, s_back, min_t_frac);
    }
    let spec_int = max(s_back * w0 + s_front * w1, Color3(0.0));

    // Resolve entry-face albedo (+ optional material & normal residual).
    var albedo: vec3<f32>;
    let has_chart = in.chart_info.x != 0xfffffffeu;
    var s0: u32 = 0u;
    var s1: u32 = 0u;
    var s2: u32 = 0u;
    var w: vec3<f32> = vec3<f32>(1.0, 0.0, 0.0);
    var chart_rough_u: f32 = 0.0;
    if (!has_chart) {
        albedo = unpack4x8unorm(in.chart_info.y).xyz;
    } else {
        let offset = i32(in.chart_info.x);
        let chart_meta = in.chart_info.y;
        let n = i32(chart_meta & 0xffffu);
        if (n <= 1) {
            s0 = u32(offset);
            s1 = s0;
            s2 = s0;
            let a0 = unpack4x8unorm(ft_albedo[s0]);
            albedo = a0.xyz;
            chart_rough_u = a0.w;
        } else {
            let c0 = (chart_meta >> 16u) & 3u;
            let c1 = (chart_meta >> 18u) & 3u;
            let c2 = (chart_meta >> 20u) & 3u;

            let b_oz = vec4<f32>(
                f32(in.d_front_b0.w),
                f32(in.d_back_b1.w),
                f32(in.s_front_b2.w),
                f32(in.s_back_b3.w),
            );
            var uvw = max(vec3<f32>(b_oz[c0], b_oz[c1], b_oz[c2]), vec3<f32>(0.0));
            uvw /= max(uvw.x + uvw.y + uvw.z, 1e-20);

            let xy = uvw.yz * f32(n - 1);
            let ii = min(i32(floor(xy.x)), n - 2);
            var jj = min(i32(floor(xy.y)), n - 2);
            if (ii + jj >= n - 1 && jj > 0) {
                jj -= 1;
            }
            let fx = xy.x - f32(ii);
            let fy = xy.y - f32(jj);
            let row_j = offset + jj * n - ((jj * (jj - 1)) >> 1u);
            let row_j1 = row_j + (n - jj);

            if (fx + fy > 1.0 && ii + jj < n - 2) {
                s0 = u32(row_j + ii + 1);
                s1 = u32(row_j1 + ii);
                s2 = u32(row_j1 + ii + 1);
                w = vec3<f32>(1.0 - fy, 1.0 - fx, fx + fy - 1.0);
            } else {
                s0 = u32(row_j + ii);
                s1 = u32(row_j + ii + 1);
                s2 = u32(row_j1 + ii);
                w = vec3<f32>(1.0 - fx - fy, fx, fy);
            }
            let a0 = unpack4x8unorm(ft_albedo[s0]);
            let a1 = unpack4x8unorm(ft_albedo[s1]);
            let a2 = unpack4x8unorm(ft_albedo[s2]);
            let a_interp = a0 * w.x + a1 * w.y + a2 * w.z;
            albedo = a_interp.xyz;
            chart_rough_u = a_interp.w;
        }
    }

    let hdri_diff_scale = env_params.params0.x * env_params.params1.x;
    let hdri_spec_scale = env_params.params0.x * env_params.params1.y;
    let do_direct_px = snapshot.lights >= 1u && snapshot.lights <= 4u;
    let do_char_shadow = char_shadow.params.w > 0.5;
    var direct = vec3<f32>(0.0);
    var hdri_diff = vec3<f32>(0.0);
    var hdri_spec = vec3<f32>(0.0);
    var world_p = vec3<f32>(0.0);
    var have_world_p = false;

    if (do_direct_px || hdri_diff_scale > 0.0 || hdri_spec_scale > 0.0 || do_char_shadow) {
        let c2w = mat3x3<f32>(uniforms.c2w_col0.xyz, uniforms.c2w_col1.xyz, uniforms.c2w_col2.xyz);
        let ray_world = c2w * vec3<f32>(ray_xy, 1.0);
        world_p = uniforms.cam_pos_pad.xyz + ray_world * z_f;
        have_world_p = true;
        if (do_direct_px || hdri_diff_scale > 0.0 || hdri_spec_scale > 0.0) {
        var m = unpack_material_ft(cell_materials[in.tet_id]);
        if (has_chart && ft_info.y != 0u) {
            m.roughness = 0.04 + 0.96 * chart_rough_u;
            let mat_v = unpack4x8unorm(ft_material[s0]) * w.x
                      + unpack4x8unorm(ft_material[s1]) * w.y
                      + unpack4x8unorm(ft_material[s2]) * w.z;
            m.f0 = mat_v.xyz;
            m.retro = select(mat_v.w, mat_v.w * mat_v.w * mat_v.w, ft_info.w != 0u);
        }
        let p = world_p;
        let v = -energy_unit(ray_world);
        let n_vec = vec3<f32>(in.n_sky.xyz);
        let n_len = length(n_vec);
        let n_geom = select(vec3<f32>(0.0, 0.0, 1.0), n_vec / n_len, n_len > 1e-5);
        // Smoothly attenuate back-facing / degenerate sliver tets using geometric normal so
        // normal-map tilts never carve silhouette holes while keeping grazing speckles suppressed.
        let back_fade = select(0.0, smoothstep(-0.30, 0.05, dot(n_geom, v)), n_len > 1e-5);
        var n_raw = n_geom;
        if (has_chart && ft_info.z != 0u && n_len > 1e-5) {
            let tex_dn = unpack_dn_ft(ft_normal[s0]) * w.x
                       + unpack_dn_ft(ft_normal[s1]) * w.y
                       + unpack_dn_ft(ft_normal[s2]) * w.z;
            let n_sum = n_raw + tex_dn;
            let ns_len = length(n_sum);
            if (ns_len > 1e-5) {
                n_raw = n_sum / ns_len;
            }
        }
        let co_raw = dot(n_raw, v);
        // Direct lights use the unbent one-sided surface normal (matching sdir shared_ray_flash
        // and volumetric_relight): back-facing slivers evaluate to 0 instead of being bent onto
        // co=0.05 where the retroreflection lobe peaks at 12x normal incidence. Smoothly taper
        // razor-grazing slivers (co_raw in (0, 0.08)) so silhouettes never sparkle.
        let direct_fade = select(
            0.0,
            smoothstep(0.0, 0.08, co_raw) * smoothstep(-0.08, 0.08, dot(n_geom, v)),
            n_len > 1e-5,
        );

        if (do_direct_px && direct_fade > 0.0) {
            let vis_vec = vec4<f32>(in.vis03) * f32(sf_f);
            for (var li = 0u; li < snapshot.lights; li++) {
                let vis = clamp(vis_vec[li], 0.0, 1.0);
                if (vis <= 0.0) {
                    continue;
                }
                let lamp = snapshot.lamps[li];
                let delta = lamp.position.xyz - p;
                let dist2 = dot(delta, delta);
                let inv_d = inverseSqrt(max(dist2, 1e-12));
                let l = delta * inv_d;
                var emission = 1.0;
                if (lamp.position.w > 0.5) {
                    emission = smoothstep(
                        lamp.direction.w,
                        min(1.0, lamp.direction.w + 0.1),
                        dot(-l, lamp.direction.xyz),
                    );
                }
                let power = lamp.color.rgb * (lamp.color.w * emission * vis / max(dist2, 1e-6));
                direct += energy_source(n_raw, l, v, m.roughness, m.f0, albedo, m.retro) * power;
            }
            direct *= direct_fade;
        }

        // HDRI diffuse/specular keep the view-hemisphere bent normal for smooth grazing rims.
        let n = select(n_raw, energy_unit(n_raw + (0.05 - co_raw) * v), co_raw < 0.05);
        let co = max(dot(n, v), 0.05);

        if (hdri_diff_scale > 0.0 || (hdri_spec_scale > 0.0 && back_fade > 0.0)) {
            let sky_vis = clamp(f32(in.n_sky.w) * f32(sf_f), 0.0, 1.0);
            let ao_eff = mix(1.0, sky_vis, env_params.params1.z);
            let cs = env_params.params0.yz;
            let n_dir = rotate_yaw_z_ft(n, cs);
            let eo_lut = energy_lookup(m.roughness, co);
            let fb = m.f0 + (1.0 - m.f0) / 21.0;
            let C_o = fb * fb * eo_lut.z / max(1.0 - fb * (1.0 - eo_lut.z), vec3<f32>(1e-6));
            if (hdri_diff_scale > 0.0) {
                let co_g = dot(n_geom, v);
                let n_diff_g = select(n_geom, energy_unit(n_geom + (0.05 - co_g) * v), co_g < 0.05);
                let n_diff_dir = rotate_yaw_z_ft(n_diff_g, cs);
                let irr = textureSampleLevel(env_irradiance, env_sampler, n_diff_dir, 0.0).rgb;
                let eo_total = clamp(
                    m.f0 * eo_lut.x + (1.0 - m.f0) * eo_lut.y + C_o * (1.0 - eo_lut.x),
                    vec3<f32>(0.0),
                    vec3<f32>(1.0),
                );
                let diff_fade = select(1.0, smoothstep(-0.75, -0.45, co_g), n_len > 1e-5);
                hdri_diff = (1.0 - m.retro) * (1.0 - eo_total) * irr
                    * (hdri_diff_scale * ao_eff * diff_fade);
            }
            if (hdri_spec_scale > 0.0 && back_fade > 0.0) {
                let spec_ao = clamp(
                    pow(co + ao_eff, exp2(-16.0 * m.roughness - 1.0)) - 1.0 + ao_eff,
                    0.0,
                    1.0,
                );
                let max_mip = env_params.params0.w;
                let r_dir = rotate_yaw_z_ft(reflect(-v, n), cs);
                // Inverse of quadratic prefilter roughness mapping r = 0.04 + 0.96 * (mip / max_mip)^2
                let lod = sqrt(clamp((m.roughness - 0.04) / 0.96, 0.0, 1.0)) * max_mip;
                let env_spec = textureSampleLevel(env_cube, env_sampler, r_dir, lod).rgb;
                let env_broad = textureSampleLevel(env_cube, env_sampler, n_dir, max_mip).rgb;
                hdri_spec = (1.0 - m.retro)
                    * ((m.f0 * eo_lut.x + (1.0 - m.f0) * eo_lut.y) * env_spec
                       + C_o * (1.0 - eo_lut.x) * env_broad)
                    * (hdri_spec_scale * spec_ao * back_fade);
            }
        }
        }
    }

    // diff_int carries direct diffuse when lights > 4 (0 when lights <= 4); hdri_diff is per-pixel.
    // spec_int carries probe specular (when lights <= 4) or direct+probe specular (when lights > 4).
    let diff_total = vec3<f32>(diff_int) + hdri_diff * alpha;
    var rgb: vec3<f32>;
    if (do_char_shadow && have_world_p) {
        let occ = eval_char_shadow(world_p);
        let ao_mul = 1.0 - occ.y;
        if (char_shadow.extra.y > 0.5) {
            let direct_mul = (1.0 - clamp(occ.x * 0.94, 0.0, 0.96)) * ao_mul;
            let amb_mul = (1.0 - clamp(occ.x * char_shadow.params.x, 0.0, 0.88)) * ao_mul;
            rgb = (diff_total * albedo + hdri_spec * alpha + vec3<f32>(spec_int)) * amb_mul
                + direct * (alpha * direct_mul);
        } else {
            let env_mul = char_shadow_tint(occ.x, char_shadow.params.x, char_shadow.extra.w) * ao_mul;
            rgb = (diff_total * albedo + hdri_spec * alpha) * env_mul
                + (direct * alpha + vec3<f32>(spec_int)) * ao_mul;
        }
    } else {
        rgb = diff_total * albedo + (direct + hdri_spec) * alpha + vec3<f32>(spec_int);
    }
    return vec4<f32>(rgb, alpha) * in.params.z;
}

struct OverdrawVsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) inv_z_back: f32,
    @location(1) @interpolate(flat) params: vec3<f32>,
};

@vertex
fn vs_overdraw(@builtin(vertex_index) vid: u32) -> OverdrawVsOut {
    let tet = vid / 5u;
    let pos_depth = verts[vid * 2u + 0u];
    let td = tet_data[tet];
    let inv_near = 1.0 / uniforms.near_plane;
    let inv_far = 1.0 / uniforms.far_plane;
    var out: OverdrawVsOut;
    out.position = vec4<f32>(pos_depth.xy, pos_depth.z, 1.0);
    out.inv_z_back = fma(pos_depth.w, inv_far - inv_near, inv_near);
    out.params = td.xyz;
    return out;
}

@fragment
fn fs_overdraw(in: OverdrawVsOut) -> @location(0) vec4<f32> {
    let inv_near = 1.0 / uniforms.near_plane;
    let inv_far = 1.0 / uniforms.far_plane;
    var z_f = 1.0 / fma(in.position.z, inv_far - inv_near, inv_near);
    let z_b = 1.0 / max(in.inv_z_back, inv_far);
    let ray_xy = (in.position.xy - uniforms.intrinsics.zw) / uniforms.intrinsics.xy;
    let ray_scale = sqrt(dot(ray_xy, ray_xy) + 1.0);
    if (uniforms.min_t > 0.0 && z_f < uniforms.min_t) {
        z_f = min(z_b, max(z_f, uniforms.min_t / ray_scale));
    }
    let od = min(in.params.y * max(z_b - z_f, 0.0) * ray_scale, 88.0);
    let alpha = (1.0 - exp(-od)) * in.params.z;
    return vec4<f32>(1.0, alpha, 0.0, 0.0);
}
