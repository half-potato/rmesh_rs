// HDRI equirectangular-to-cubemap conversion, GGX specular prefiltering, and
// cosine-weighted diffuse irradiance prefiltering (Z-up: world up = (0, 0, -1)).
// Prepended with `probe_cube.wgsl` (`cube_direction`).

struct PrefilterSettings {
    size: u32,
    level: u32,
    levels: u32,
    samples: u32,
}

@group(0) @binding(0) var<uniform> settings: PrefilterSettings;
@group(0) @binding(1) var equirect_tex: texture_2d<f32>;
@group(0) @binding(2) var env_sampler: sampler;
@group(0) @binding(3) var output_tex: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(4) var cube_in: texture_cube<f32>;

const PI: f32 = 3.141592653589793;
const TWO_PI: f32 = 6.283185307179586;

@compute @workgroup_size(8, 8)
fn equirect_to_cube(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= settings.size || id.y >= settings.size || id.z >= 6u) {
        return;
    }
    let d = cube_direction(id.xy, settings.size, id.z);
    // World up is -Z (matching sdir EnergyLighting & rmesh Camera).
    // Row 0 (v = 0) of standard lat-long equirectangular maps is zenith (-Z).
    let u = fract(atan2(d.y, d.x) / TWO_PI);
    let v = acos(clamp(-d.z, -1.0, 1.0)) / PI;
    let rgb = textureSampleLevel(equirect_tex, env_sampler, vec2f(u, v), 0.0).rgb;
    let clamped = clamp(rgb, vec3f(0.0), vec3f(65504.0));
    textureStore(output_tex, vec2i(id.xy), i32(id.z), vec4f(clamped, 1.0));
}

@compute @workgroup_size(8, 8)
fn downsample_cube(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= settings.size || id.y >= settings.size || id.z >= 6u) {
        return;
    }
    let d = cube_direction(id.xy, settings.size, id.z);
    let rgb = textureSampleLevel(cube_in, env_sampler, d, 0.0).rgb;
    textureStore(output_tex, vec2i(id.xy), i32(id.z), vec4f(clamp(rgb, vec3f(0.0), vec3f(65504.0)), 1.0));
}

@compute @workgroup_size(8, 8)
fn prefilter_ggx(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= settings.size || id.y >= settings.size || id.z >= 6u) {
        return;
    }
    let n = cube_direction(id.xy, settings.size, id.z);
    // Quadratic mip->roughness mapping allocates 4x finer mip resolution to shiny surfaces
    // (r in [0.04, 0.35]) where GGX lobe width varies most rapidly.
    let frac = f32(settings.level) / f32(max(settings.levels - 1u, 1u));
    let r = 0.04 + 0.96 * frac * frac;
    let a = r * r;
    let a2 = a * a;
    let up = select(vec3f(0.0, 0.0, 1.0), vec3f(1.0, 0.0, 0.0), abs(n.z) > 0.999);
    let tangent = normalize(cross(up, n));
    let bitangent = cross(n, tangent);
    let src_dim = f32(textureDimensions(cube_in).x);
    let sa_texel = 4.0 * PI / max(6.0 * src_dim * src_dim, 1.0);
    let max_src_mip = f32(max(settings.levels - 1u, 1u));
    let n_samp = max(settings.samples, 1u);
    var sum = vec3f(0.0);
    var weight = 0.0;
    for (var i = 0u; i < n_samp; i++) {
        let u = (f32(i) + 0.5) / f32(n_samp);
        let v = f32(reverseBits(i)) * 2.3283064365386963e-10;
        let phi = TWO_PI * v;
        let ct = sqrt((1.0 - u) / (1.0 + (a2 - 1.0) * u));
        let st = sqrt(max(1.0 - ct * ct, 0.0));
        let h = tangent * (cos(phi) * st) + bitangent * (sin(phi) * st) + n * ct;
        let l = 2.0 * dot(n, h) * h - n;
        let nl = max(dot(n, l), 0.0);
        if (nl > 0.0) {
            // Filtered importance sampling (Krivánek & Colbert / Karis) prevents HDR fireflies
            // on sharp peaks (e.g. sun discs / studio softboxes) while staying white-furnace exact.
            let denom = ct * ct * (a2 - 1.0) + 1.0;
            let D = a2 / max(PI * denom * denom, 1e-12);
            let pdf = max(D * 0.25, 1e-6);
            let sa_sample = 1.0 / (f32(n_samp) * pdf);
            let mip_s = clamp(0.5 * log2(sa_sample / sa_texel) + 0.75, 0.0, max_src_mip);
            sum += textureSampleLevel(cube_in, env_sampler, l, mip_s).rgb * nl;
            weight += nl;
        }
    }
    let out_rgb = clamp(sum / max(weight, 1e-8), vec3f(0.0), vec3f(65504.0));
    textureStore(output_tex, vec2i(id.xy), i32(id.z), vec4f(out_rgb, 1.0));
}

// Cosine-weighted hemispherical irradiance / pi so a constant unit environment L = 1
// produces exact irradiance_div_pi = 1.0 (white-furnace energy conservation).
@compute @workgroup_size(8, 8)
fn prefilter_irradiance(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= settings.size || id.y >= settings.size || id.z >= 6u) {
        return;
    }
    let n = cube_direction(id.xy, settings.size, id.z);
    let up = select(vec3f(0.0, 0.0, 1.0), vec3f(1.0, 0.0, 0.0), abs(n.z) > 0.999);
    let tangent = normalize(cross(up, n));
    let bitangent = cross(n, tangent);
    let src_dim = f32(textureDimensions(cube_in).x);
    let sa_texel = 4.0 * PI / max(6.0 * src_dim * src_dim, 1.0);
    let max_src_mip = f32(max(settings.levels - 1u, 1u));
    var sum = vec3f(0.0);
    let n_samp = max(settings.samples, 1u);
    for (var i = 0u; i < n_samp; i++) {
        let u = (f32(i) + 0.5) / f32(n_samp);
        let v = f32(reverseBits(i)) * 2.3283064365386963e-10;
        let phi = TWO_PI * v;
        let ct = sqrt(max(1.0 - u, 0.0));
        let st = sqrt(max(u, 0.0));
        let l = tangent * (cos(phi) * st) + bitangent * (sin(phi) * st) + n * ct;
        let pdf = max(ct / PI, 1e-4);
        let sa_sample = 1.0 / (f32(n_samp) * pdf);
        let mip_s = clamp(0.5 * log2(sa_sample / sa_texel) + 0.5, 0.0, max_src_mip);
        sum += textureSampleLevel(cube_in, env_sampler, l, mip_s).rgb;
    }
    let out_rgb = clamp(sum / f32(n_samp), vec3f(0.0), vec3f(65504.0));
    textureStore(output_tex, vec2i(id.xy), i32(id.z), vec4f(out_rgb, 1.0));
}
