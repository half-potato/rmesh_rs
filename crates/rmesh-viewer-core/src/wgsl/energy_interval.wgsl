// Integrate perspective-weighted cell-corner radiance pre-interpolated at the
// interval vertices in interval_compute_energy.wgsl. Zero fragment storage reads.
// `Color3` is aliased to `vec3<f16>` when SHADER_F16 is enabled, else `vec3<f32>`.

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

@group(0) @binding(0) var<storage, read> uniforms: Uniforms;
@group(0) @binding(1) var<storage, read> verts: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> tet_data: array<vec4<f32>>;

struct CharShadowUniform {
    shadow_vp: mat4x4<f32>,
    params: vec4<f32>,
    contact: vec4<f32>,
    extra: vec4<f32>,
};

@group(1) @binding(0) var<uniform> char_shadow: CharShadowUniform;
@group(1) @binding(1) var char_shadow_tex: texture_depth_2d;
@group(1) @binding(2) var char_shadow_sampler: sampler_comparison;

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

struct EnergyIntervalVsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) inv_z_back: f32,
    @location(1) c_front_s: Color3,
    @location(2) c_back_s: Color3,
    // (inv_w_min, density, coverage)
    @location(3) @interpolate(flat) params: vec3<f32>,
};

@vertex
fn vs_energy(@builtin(vertex_index) vid: u32) -> EnergyIntervalVsOut {
    let tet = vid / 5u;
    let pos_depth = verts[vid * 2u + 0u];
    let packed = bitcast<vec4<u32>>(verts[vid * 2u + 1u]);
    let td = tet_data[tet];

    let c0 = unpack2x16float(packed.x);
    let c1 = unpack2x16float(packed.y);
    let c2 = unpack2x16float(packed.z);

    let inv_near = 1.0 / uniforms.near_plane;
    let inv_far = 1.0 / uniforms.far_plane;

    var out: EnergyIntervalVsOut;
    out.position = vec4<f32>(pos_depth.xy, pos_depth.z, 1.0);
    out.inv_z_back = fma(pos_depth.w, inv_far - inv_near, inv_near);
    out.c_front_s = Color3(vec3<f32>(c0.x, c0.y, c1.x));
    out.c_back_s = Color3(vec3<f32>(c1.y, c2.x, c2.y));
    out.params = td.xyz;
    return out;
}

fn phi_from_alpha(x: f32, alpha: f32) -> f32 {
    if (x < 0.02) {
        return 1.0 + x * (-0.5 + x * (1.0 / 6.0 + x * (-1.0 / 24.0)));
    }
    return alpha / x;
}

@fragment
fn main_color_only(in: EnergyIntervalVsOut) -> @location(0) vec4<f32> {
    let inv_near = 1.0 / uniforms.near_plane;
    let inv_far = 1.0 / uniforms.far_plane;

    // Hardware clips 0 <= position.z <= 1, so z_f >= near always.
    let z_f_raw = 1.0 / fma(in.position.z, inv_far - inv_near, inv_near);
    let z_b = 1.0 / max(in.inv_z_back, inv_far);

    let ray_xy = (in.position.xy - uniforms.intrinsics.zw) / uniforms.intrinsics.xy;
    let ray_scale = sqrt(dot(ray_xy, ray_xy) + 1.0);

    var z_f = z_f_raw;
    var c_front = in.c_front_s * ScalarF(z_f_raw * in.params.x);
    let c_back = in.c_back_s * ScalarF(z_b * in.params.x);

    if (uniforms.min_t > 0.0 && z_f < uniforms.min_t) {
        let start = min(z_b, max(z_f, uniforms.min_t / ray_scale));
        if (start > z_f) {
            let frac = ScalarF(clamp((start - z_f) / max(z_b - z_f, 1e-20), 0.0, 1.0));
            c_front = mix(c_front, c_back, frac);
            z_f = start;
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
    var rgb = vec3<f32>(max(c_back * w0 + c_front * w1, Color3(0.0)));
    if (char_shadow.params.w > 0.5) {
        let c2w = mat3x3<f32>(uniforms.c2w_col0.xyz, uniforms.c2w_col1.xyz, uniforms.c2w_col2.xyz);
        let p = uniforms.cam_pos_pad.xyz + (c2w * vec3<f32>(ray_xy, 1.0)) * z_f;
        let occ = eval_char_shadow(p);
        let s = clamp(occ.x * char_shadow.params.x, 0.0, 0.94);
        let tint = vec3<f32>(
            1.0 - s,
            1.0 - s * (1.0 - 0.04 * char_shadow.extra.w),
            1.0 - s * (1.0 - 0.12 * char_shadow.extra.w),
        );
        rgb *= tint * (1.0 - occ.y);
    }
    return vec4<f32>(rgb, alpha) * in.params.z;
}

@fragment
fn fs_overdraw(in: EnergyIntervalVsOut) -> @location(0) vec4<f32> {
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
