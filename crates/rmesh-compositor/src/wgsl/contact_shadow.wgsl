// Soft ground-projected contact shadow quad for grounding animated characters
// on top of the Radiance Mesh volume without rebaking.
// Uses multiplicative darkening: dst_rgb = dst_rgb * (1 - alpha).

struct ContactShadowUniforms {
    vp_col0: vec4<f32>,
    vp_col1: vec4<f32>,
    vp_col2: vec4<f32>,
    vp_col3: vec4<f32>,
    center_radius: vec4<f32>, // xyz = world ground center (lifted slightly along normal), w = radius
    axis_u: vec4<f32>,        // xyz = tangent U * radius, w = opacity [0, 1]
    axis_v: vec4<f32>,        // xyz = tangent V * radius, w = softness
}

@group(0) @binding(0) var<uniform> u: ContactShadowUniforms;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) local_uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0,  1.0),
    );
    let c = corners[vid];
    let world = u.center_radius.xyz + u.axis_u.xyz * c.x + u.axis_v.xyz * c.y;
    let vp = mat4x4<f32>(u.vp_col0, u.vp_col1, u.vp_col2, u.vp_col3);

    var out: VsOut;
    out.pos = vp * vec4<f32>(world, 1.0);
    out.local_uv = c;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let r2 = dot(in.local_uv, in.local_uv);
    if r2 >= 1.0 {
        discard;
    }
    let falloff = pow(1.0 - r2, max(u.axis_v.w, 1.0));
    let alpha = clamp(falloff * u.axis_u.w, 0.0, 0.85);
    return vec4<f32>(0.0, 0.0, 0.0, alpha);
}
