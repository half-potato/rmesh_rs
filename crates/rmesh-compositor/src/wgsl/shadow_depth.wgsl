// Depth-only shadow map pass for opaque characters and props.
// Renders into a 1024x1024 Depth32Float shadow map sampled by the Radiance Mesh
// interval shaders to cast real-time animated shadows onto the scene.

struct ShadowDrawUniforms {
    vp: mat4x4<f32>,
    model: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> u: ShadowDrawUniforms;

struct VsIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) tangent: vec4<f32>,
};

@vertex
fn vs_main(in: VsIn) -> @builtin(position) vec4<f32> {
    let world_pos = u.model * vec4<f32>(in.position, 1.0);
    return u.vp * world_pos;
}
