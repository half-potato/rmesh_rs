// Fullscreen triangle blit with optional HDRI skybox composite behind (1 - alpha).
// Zero extra render passes, zero MRTs: reads the single premultiplied Rgba16Float target.

struct SkyboxBlitUniform {
    c2w_col0: vec4<f32>,
    c2w_col1: vec4<f32>,
    c2w_col2: vec4<f32>,
    intrinsics: vec4<f32>,  // (fx, fy, cx, cy)
    screen: vec4<f32>,      // (width, height, 0, 0)
}

struct EnvUniform {
    params0: vec4<f32>,     // (intensity, cos_yaw, sin_yaw, max_mip)
    params1: vec4<f32>,     // (diffuse_scale, specular_scale, ao_strength, show_skybox)
}

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_sampler: sampler;
@group(0) @binding(2) var env_cube: texture_cube<f32>;
@group(0) @binding(3) var env_sampler: sampler;
@group(0) @binding(4) var<uniform> env_params: EnvUniform;
@group(0) @binding(5) var<uniform> sky: SkyboxBlitUniform;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32(i32(vid & 1u) * 4 - 1);
    let y = f32(i32(vid >> 1u) * 4 - 1);
    var out: VsOut;
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, 1.0 - (y * 0.5 + 0.5));
    return out;
}

fn linear_to_srgb(c: f32) -> f32 {
    let x = max(c, 0.0);
    if (x <= 0.0031308) {
        return x * 12.92;
    }
    return 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let color = textureSample(src_tex, src_sampler, in.uv);
    var lin = max(color.rgb, vec3<f32>(0.0));
    let show_sky = env_params.params1.w > 0.5 && env_params.params0.x > 0.0;
    if (show_sky && color.a < 0.999) {
        let px = in.uv * sky.screen.xy;
        let ray_cam = vec3<f32>((px - sky.intrinsics.zw) / sky.intrinsics.xy, 1.0);
        let c2w = mat3x3<f32>(sky.c2w_col0.xyz, sky.c2w_col1.xyz, sky.c2w_col2.xyz);
        let d = normalize(c2w * ray_cam);
        let cs = env_params.params0.yz;
        let d_rot = vec3<f32>(d.x * cs.x - d.y * cs.y, d.x * cs.y + d.y * cs.x, d.z);
        let bg = textureSampleLevel(env_cube, env_sampler, d_rot, 0.0).rgb * env_params.params0.x;
        lin = lin + max(1.0 - color.a, 0.0) * bg;
    }
    return vec4<f32>(
        linear_to_srgb(lin.r),
        linear_to_srgb(lin.g),
        linear_to_srgb(lin.b),
        1.0,
    );
}
