// Primitive PBR rendering: projects mesh vertices through model + VP matrices,
// evaluates glTF PBR textures (baseColor, metallicRoughness, normal, occlusion)
// under both scene HDRI IBL and up to 16 dynamic point/spot lights.

struct PrimitiveUniforms {
    vp_col0: vec4<f32>,
    vp_col1: vec4<f32>,
    vp_col2: vec4<f32>,
    vp_col3: vec4<f32>,
    model_col0: vec4<f32>,
    model_col1: vec4<f32>,
    model_col2: vec4<f32>,
    model_col3: vec4<f32>,
    color: vec4<f32>,
    roughness_factor: f32,
    metallic_factor: f32,
    occlusion_strength: f32,
    normal_scale: f32,
    tex_flags: u32,
}

struct SceneLamp {
    position: vec4<f32>,   // xyz = pos, w > 0.5 => spotlight
    color: vec4<f32>,      // rgb = linear color, w = intensity * shadow_factor
    direction: vec4<f32>,  // xyz = unit spot dir, w = cos(outer_cone)
}

struct SceneLightUniforms {
    eye_pos: vec4<f32>,
    env_params0: vec4<f32>, // (intensity, cos_yaw, sin_yaw, max_mip)
    env_params1: vec4<f32>, // (diffuse_scale, specular_scale, ao_strength, fallback_ambient)
    counts: vec4<u32>,      // x = lamp_count
    lamps: array<SceneLamp, 16>,
}

@group(0) @binding(0) var<uniform> u: PrimitiveUniforms;

@group(1) @binding(0) var base_color_tex: texture_2d<f32>;
@group(1) @binding(1) var metallic_roughness_tex: texture_2d<f32>;
@group(1) @binding(2) var normal_tex: texture_2d<f32>;
@group(1) @binding(3) var occlusion_tex: texture_2d<f32>;
@group(1) @binding(4) var mat_sampler: sampler;

@group(2) @binding(0) var<uniform> sl: SceneLightUniforms;
@group(2) @binding(1) var env_cube: texture_cube<f32>;
@group(2) @binding(2) var env_irradiance: texture_cube<f32>;
@group(2) @binding(3) var env_sampler: sampler;

const PI: f32 = 3.14159265359;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) world_tangent: vec3<f32>,
    @location(4) tangent_w: f32,
}

@vertex
fn vs_main(
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) tangent: vec4<f32>,
) -> VsOut {
    let model = mat4x4<f32>(u.model_col0, u.model_col1, u.model_col2, u.model_col3);
    let vp = mat4x4<f32>(u.vp_col0, u.vp_col1, u.vp_col2, u.vp_col3);

    let world_pos = model * vec4<f32>(position, 1.0);
    let model3 = mat3x3<f32>(model[0].xyz, model[1].xyz, model[2].xyz);
    let wn = normalize(model3 * normal);
    let wt = normalize(model3 * tangent.xyz);

    var out: VsOut;
    out.pos = vp * world_pos;
    out.world_pos = world_pos.xyz;
    out.world_normal = wn;
    out.uv = uv;
    out.world_tangent = wt;
    out.tangent_w = tangent.w;
    return out;
}

fn rotate_yaw_z(d: vec3<f32>, cs: vec2<f32>) -> vec3<f32> {
    return vec3<f32>(d.x * cs.x - d.y * cs.y, d.x * cs.y + d.y * cs.x, d.z);
}

fn distribution_ggx(ndoth: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let d = ndoth * ndoth * (a2 - 1.0) + 1.0;
    return a2 / max(PI * d * d, 1e-6);
}

fn geometry_smith(ndotv: f32, ndotl: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) / 8.0;
    let gv = ndotv / max(ndotv * (1.0 - k) + k, 1e-5);
    let gl = ndotl / max(ndotl * (1.0 - k) + k, 1e-5);
    return gv * gl;
}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    let m = clamp(1.0 - cos_theta, 0.0, 1.0);
    let m2 = m * m;
    return f0 + (vec3<f32>(1.0) - f0) * (m2 * m2 * m);
}

fn fresnel_schlick_roughness(cos_theta: f32, f0: vec3<f32>, roughness: f32) -> vec3<f32> {
    let m = clamp(1.0 - cos_theta, 0.0, 1.0);
    let m2 = m * m;
    return f0 + (max(vec3<f32>(1.0 - roughness), f0) - f0) * (m2 * m2 * m);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    var base_color = u.color;
    if (u.tex_flags & 1u) != 0u {
        base_color = base_color * textureSample(base_color_tex, mat_sampler, in.uv);
    }

    var roughness = clamp(u.roughness_factor, 0.04, 1.0);
    var metallic = clamp(u.metallic_factor, 0.0, 1.0);
    if (u.tex_flags & 2u) != 0u {
        let mr = textureSample(metallic_roughness_tex, mat_sampler, in.uv);
        roughness = clamp(roughness * mr.g, 0.04, 1.0);
        metallic = clamp(metallic * mr.b, 0.0, 1.0);
    }

    var n = normalize(in.world_normal);
    if (u.tex_flags & 4u) != 0u {
        let ts_raw = textureSample(normal_tex, mat_sampler, in.uv).rgb * 2.0 - 1.0;
        let ts = normalize(vec3<f32>(ts_raw.x * u.normal_scale, ts_raw.y * u.normal_scale, ts_raw.z));
        let t_raw = in.world_tangent - n * dot(in.world_tangent, n);
        if dot(t_raw, t_raw) > 1e-6 {
            let T = normalize(t_raw);
            let B = normalize(cross(n, T)) * in.tangent_w;
            n = normalize(mat3x3<f32>(T, B, n) * ts);
        }
    }

    var occlusion = 1.0;
    if (u.tex_flags & 8u) != 0u {
        let ao_s = textureSample(occlusion_tex, mat_sampler, in.uv).r;
        occlusion = mix(1.0, ao_s, u.occlusion_strength);
    }

    let v = normalize(sl.eye_pos.xyz - in.world_pos);
    let ndotv = max(dot(n, v), 0.001);
    let albedo = base_color.rgb;
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);

    var lo = vec3<f32>(0.0);

    // Direct point/spot lights (matching energy_vertex.wgsl attenuation & spotlight cones)
    let lamp_count = min(sl.counts.x, 16u);
    for (var i = 0u; i < lamp_count; i = i + 1u) {
        let lamp = sl.lamps[i];
        let delta = lamp.position.xyz - in.world_pos;
        let dist2 = max(dot(delta, delta), 0.04);
        let dist = sqrt(dist2);
        let l = delta / dist;
        var emission = 1.0;
        if lamp.position.w > 0.5 {
            emission = smoothstep(
                lamp.direction.w,
                min(1.0, lamp.direction.w + 0.1),
                dot(-l, lamp.direction.xyz),
            );
        }
        let radiance = lamp.color.rgb * (lamp.color.w * emission / dist2);
        // Subtle indirect ground/scene bounce fill so the unlit side of a character in night
        // lighting stays grounded instead of collapsing to flat black silhouette.
        let bounce_radiance = lamp.color.rgb * (lamp.color.w * (0.25 + 0.75 * emission) / (dist2 + 0.45));
        let ground_hemi = 0.5 + 0.5 * clamp(n.z, -1.0, 1.0); // +Z is down toward lit ground
        lo = lo + albedo * (1.0 - metallic) * bounce_radiance * (0.075 * (0.45 + 0.55 * ground_hemi)) * occlusion;

        let ndotl = max(dot(n, l), 0.0);
        if ndotl <= 0.0 {
            continue;
        }
        let h = normalize(v + l);
        let ndoth = max(dot(n, h), 0.0);
        let hdotv = max(dot(h, v), 0.0);

        let d_term = distribution_ggx(ndoth, roughness);
        let g_term = geometry_smith(ndotv, ndotl, roughness);
        let f_term = fresnel_schlick(hdotv, f0);
        let spec = (d_term * g_term * f_term) / max(4.0 * ndotv * ndotl, 1e-4);
        let kd = (vec3<f32>(1.0) - f_term) * (1.0 - metallic);
        lo = lo + (kd * albedo / PI + spec) * radiance * ndotl;
    }

    // HDRI image-based lighting (matching energy_vertex.wgsl yaw & roughness mip map)
    let env_inten = sl.env_params0.x;
    if env_inten > 0.0 {
        let cs = sl.env_params0.yz;
        let max_mip = sl.env_params0.w;
        let n_dir = rotate_yaw_z(n, cs);
        let r_dir = rotate_yaw_z(reflect(-v, n), cs);
        let f_ibl = fresnel_schlick_roughness(ndotv, f0, roughness);
        let kd_ibl = (vec3<f32>(1.0) - f_ibl) * (1.0 - metallic);
        let irr = textureSampleLevel(env_irradiance, env_sampler, n_dir, 0.0).rgb;
        let lod = sqrt(clamp((roughness - 0.04) / 0.96, 0.0, 1.0)) * max_mip;
        let prefiltered = textureSampleLevel(env_cube, env_sampler, r_dir, lod).rgb;
        let diff_ibl = kd_ibl * albedo * irr * (env_inten * sl.env_params1.x);
        let spec_ibl = prefiltered * f_ibl * (env_inten * sl.env_params1.y);
        lo = lo + (diff_ibl + spec_ibl) * occlusion;
    } else if lamp_count == 0u || sl.env_params1.w > 0.0 {
        // Fallback directional studio light when neither HDRI nor lamps are active
        let light_dir = normalize(vec3<f32>(0.6, 0.5, -0.7));
        let hemi = 0.28 + 0.72 * max(dot(n, light_dir), 0.0);
        let scale = select(sl.env_params1.w, 1.0, lamp_count == 0u);
        lo = lo + albedo * hemi * occlusion * scale;
    }

    return vec4<f32>(max(lo, vec3<f32>(0.0)), 1.0);
}
