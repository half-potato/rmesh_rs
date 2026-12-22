struct Frame { eye:vec4f, probe:vec4f, counts:vec4u, components:vec4f, probes:array<vec4f,5>, influence:vec4f, trace_counts:vec4u }
@group(0) @binding(0) var<uniform> frame:Frame;
@group(0) @binding(1) var<storage,read> vertices:array<f32>;
@group(0) @binding(2) var<storage,read> indices:array<vec4u>;
@group(0) @binding(3) var<storage,read> density:array<f32>;
@group(0) @binding(4) var<storage,read> neighbors:array<vec4i>;
@group(0) @binding(5) var<storage,read> diffuse:array<vec2u>;
@group(0) @binding(6) var<storage,read> shadow_geometry:array<vec4u>;
@group(0) @binding(7) var output:texture_storage_2d_array<rgba16float,write>;
@group(0) @binding(10) var<storage,read_write> probe_hits_rw:array<vec2u>;
@group(0) @binding(11) var<storage,read> probe_hits:array<vec2u>;
@group(0) @binding(12) var<storage,read_write> cell_seen:array<atomic<u32>>;

const PROBE_HIT_CAP:u32 = 96u;
const PROBE_HIT_END:u32 = 0xffffffffu;
const PROBE_HIT_OVERFLOW:u32 = 0xfffffffeu;
const PROBE_MIN_W:f32 = 2e-4;
const PROBE_MIN_TRANS:f32 = 0.002;

struct Node {lo:vec3f,left:i32,hi:vec3f,right:i32}
fn shadow_node(i:u32)->Node {
    let b=1u+i*2u;
    let n0=shadow_geometry[b];
    let n1=shadow_geometry[b+1u];
    return Node(vec3f(bitcast<f32>(n0.x),bitcast<f32>(n0.y),bitcast<f32>(n0.z)),bitcast<i32>(n0.w),
    vec3f(bitcast<f32>(n1.x),bitcast<f32>(n1.y),bitcast<f32>(n1.z)),bitcast<i32>(n1.w));
}
fn shadow_face(i:u32)->u32{return shadow_geometry[1u+shadow_geometry[0].x*2u+(i>>2u)][i&3u];}
fn shadow_epsilon()->f32{return frame.probe.w;}
fn shadow_limit()->u32{return 4096u;}
fn shadow_cutoff()->f32{return 12.0;}
fn shadow_boundary_only()->bool{return true;}
fn active_tet_count()->u32{return frame.trace_counts.x;}

// Precompute static SoA ray-segment (cell, weight) lists for all 5x6x64x64 probe rays
// once per geometry revision, and collect the compact unique set of touched cells so
// bake_diffuse only shades cells actually seen by the reflection probes.
@compute @workgroup_size(8,8)
fn capture_cache(@builtin(global_invocation_id) id:vec3u){
    let dim=u32(frame.influence.z);
    if(id.x>=dim || id.y>=dim){return;}
    let probe=frame.probes[id.z/6u];
    let d=cube_direction(id.xy,dim,id.z%6u);let o=probe.xyz;
    let stride=dim*dim*30u;
    let ray=(id.z*dim+id.y)*dim+id.x;
    var t=0.0;var current=bitcast<i32>(probe.w);var trans=1.0;
    var count=0u;var overflow=false;
    for(var step=0u;step<4096u;step++){
        let seg=segment(o,d,t,frame.eye.w,current);
        if(seg.cell>=0 && u32(seg.cell)<active_tet_count()){
            let cell=u32(seg.cell);
            let rho=max(density[cell],0.0);
            let dt=max(seg.end-t,0.0);
            if(rho>0.0 && dt>0.0){
                let next_trans=trans*exp(-rho*dt);
                let w=trans-next_trans;
                trans=next_trans;
                if(w>PROBE_MIN_W){
                    let word=cell>>5u;
                    let bit=1u<<(cell&31u);
                    atomicOr(&cell_seen[word],bit);
                    if(!overflow){
                        if(count<PROBE_HIT_CAP){
                            probe_hits_rw[count*stride+ray]=vec2u(cell,bitcast<u32>(w));
                            count+=1u;
                        } else {
                            overflow=true;
                        }
                    }
                }
            }
        }
        if(!seg.hit || seg.end>=frame.eye.w || trans<PROBE_MIN_TRANS){break;}
        t=seg.end;current=seg.next;
    }
    if(overflow){
        probe_hits_rw[ray]=vec2u(PROBE_HIT_OVERFLOW,0u);
    } else if(count<PROBE_HIT_CAP){
        probe_hits_rw[count*stride+ray]=vec2u(PROBE_HIT_END,0u);
    }
}

// Replay SoA-coalesced cached probe ray segments against updated cell diffuse radiance.
// Overflow rays execute the exact volume raymarch fallback.
@compute @workgroup_size(8,8)
fn capture(@builtin(global_invocation_id) id:vec3u){
    let size=textureDimensions(output);if(id.x>=size.x || id.y>=size.y){return;}
    let stride=size.x*size.y*30u;
    let ray=(id.z*size.y+id.y)*size.x+id.x;
    let h0=probe_hits[ray];
    var rgb=vec3f(0.0);
    if(h0.x==PROBE_HIT_OVERFLOW){
        let probe=frame.probes[id.z/6u];
        let d=cube_direction(id.xy,size.x,id.z%6u);let o=probe.xyz;
        var t=0.0;var current=bitcast<i32>(probe.w);var trans=1.0;
        for(var step=0u;step<4096u;step++){
            let seg=segment(o,d,t,frame.eye.w,current);
            if(seg.cell>=0 && u32(seg.cell)<active_tet_count()){
                let cell=u32(seg.cell);
                let rho=max(density[cell],0.0);
                let dt=max(seg.end-t,0.0);
                if(rho>0.0 && dt>0.0){
                    let next_trans=trans*exp(-rho*dt);
                    let w=trans-next_trans;
                    trans=next_trans;
                    if(w>PROBE_MIN_W){
                        let packed=diffuse[cell];
                        let c=vec3f(unpack2x16float(packed.x),unpack2x16float(packed.y).x);
                        rgb+=w*c;
                    }
                }
            }
            if(!seg.hit || seg.end>=frame.eye.w || trans<PROBE_MIN_TRANS){break;}
            t=seg.end;current=seg.next;
        }
    } else if(h0.x!=PROBE_HIT_END){
        let p0=diffuse[h0.x];
        rgb+=bitcast<f32>(h0.y)*vec3f(unpack2x16float(p0.x),unpack2x16float(p0.y).x);
        for(var s=1u;s<PROBE_HIT_CAP;s++){
            let h=probe_hits[s*stride+ray];
            if(h.x==PROBE_HIT_END){break;}
            let packed=diffuse[h.x];
            let c=vec3f(unpack2x16float(packed.x),unpack2x16float(packed.y).x);
            rgb+=bitcast<f32>(h.y)*c;
        }
    }
    textureStore(output,vec2i(id.xy),i32(id.z),vec4f(min(rgb,vec3f(65504.0)),1.0));
}

@group(0) @binding(8) var<storage,read_write> weights:array<f32>;
@group(0) @binding(9) var<storage,read> vertex_meta:array<vec4u>;
// Normalize spatial influence before visibility. A blocked set must stay dark.
// Dispatched in Morton order with id.z = probe index so each workgroup traces
// coherent rays from nearby vertices toward the same probe.
@compute @workgroup_size(64)
fn cache_visibility(@builtin(global_invocation_id) id:vec3u){
    let work=id.x+id.y*65535u*64u;if(work>=frame.counts.x){return;}
    let j=id.z;
    let sample_meta=vertex_meta[work];
    let i=sample_meta.z;
    let vpos=vertex(i);
    let inv_r=1.0/frame.influence.x;
    var total=0.0;var spatial_j=0.0;
    for(var k=0u;k<5u;k++){
        let q=length(vpos-frame.probes[k].xyz)*inv_r;
        let falloff=max(1.0-q*q,0.0);
        let s=falloff*falloff;
        total+=s;
        if(k==j){spatial_j=s;}
    }
    var weight=0.0;
    if(spatial_j>0.0){
        let probe=frame.probes[j];
        let anchor=sample_meta.x;
        var p=vpos;
        var cell=-1;
        if(anchor!=0xffffffffu){
            let tv=tet(anchor);
            let center=(tv[0]+tv[1]+tv[2]+tv[3])*0.25;
            p=mix(vpos,center,0.0001);
            cell=i32(anchor);
        }
        let delta=probe.xyz-p;
        let distance=length(delta);
        let far=max(distance-shadow_epsilon(),0.0);
        var tau=0.0;var t=0.0;var completed=far<=0.0;
        let dir=delta/max(distance,1e-30);
        for(var step=0u;step<4096u && !completed;step++){
            let seg=segment(p,dir,t,far,cell);
            if(seg.cell>=0 && u32(seg.cell)<active_tet_count()){tau+=max(density[u32(seg.cell)],0.0)*max(seg.end-t,0.0);}
            completed=seg.end>=far || !seg.hit || tau>=12.0;
            t=seg.end;cell=seg.next;
        }
        let trans=select(0.0,exp(-tau),completed);
        // Apply attenuation AFTER blend normalization so overlapping probes cannot cancel it.
        let r=frame.influence.y;
        var attenuation=1.0;
        if(r>0.0){
            let dist_v=length(vpos-probe.xyz);
            attenuation=1.0/(1.0+(dist_v/r)*(dist_v/r));
        }
        weight=spatial_j/max(total,1.0)*trans*attenuation;
    }
    weights[5u*i+j]=weight;
}

@group(0) @binding(13) var<storage,read> sky_vertex_normals:array<f32>;
@group(0) @binding(14) var<storage,read_write> sky_ao_rw:array<vec2u>;

// One-time per-vertex hemispherical sky visibility + bent normal (16 cosine-weighted rays).
// Packed as 4x f16: (bent_dir.x, bent_dir.y, bent_dir.z, sky_vis) so real-time HDRI yaw
// rotation produces directional soft shadows with zero re-baking.
@compute @workgroup_size(64)
fn bake_sky_visibility(@builtin(global_invocation_id) id:vec3u){
    let work=id.x+id.y*65535u*64u;if(work>=frame.counts.x){return;}
    let sample_meta=vertex_meta[work];
    let i=sample_meta.z;
    let raw_n=vec3f(sky_vertex_normals[3u*i],sky_vertex_normals[3u*i+1u],sky_vertex_normals[3u*i+2u]);
    let n_len=length(raw_n);
    if(n_len<1e-8){
        sky_ao_rw[i]=vec2u(pack2x16float(vec2f(0.0,0.0)),pack2x16float(vec2f(-1.0,1.0)));
        return;
    }
    let n=-raw_n/n_len;
    let up=select(vec3f(0.0,0.0,1.0),vec3f(1.0,0.0,0.0),abs(n.z)>0.999);
    let tangent=normalize(cross(up,n));
    let bitangent=cross(n,tangent);

    let vpos=vertex(i);
    let anchor=sample_meta.x;
    var p=vpos;
    var start_cell=-1;
    if(anchor!=0xffffffffu){
        let tv=tet(anchor);
        let center=(tv[0]+tv[1]+tv[2]+tv[3])*0.25;
        p=mix(vpos,center,0.0001);
        start_cell=i32(anchor);
    }

    let h_u=(i*1664525u+1013904223u);
    let rot=f32(h_u & 0xffffu)*(6.28318530718/65536.0);
    // Tight local contact-AO radius with quadratic distance falloff so nearby crevices cast
    // crisp grounding shadows while indoor walls/ceilings never darken interior HDRI relighting.
    let ao_radius=min(frame.eye.w, clamp(frame.influence.x*0.07, 0.25, 0.75));
    let ao_bias=max(frame.probe.w*200.0, ao_radius*0.04);
    // Volumetric surface slabs have finite tet thickness (back/mid vertices sit inside the wall
    // behind the front density ramp). Walk cleanly along the outward normal until we clear the
    // local surface slab into free air so interior/rippled wall vertices never self-occlude,
    // while real crevices/undercuts (>> max_push) keep crisp grounding contact shadows.
    let max_push=ao_radius*0.20;
    let air_clear=ao_radius*0.05;
    var t_push=0.0;
    var air_dist=0.0;
    var exit_t=0.0;
    var exit_cell=start_cell;
    var push_cell=start_cell;
    for(var ps=0u;ps<28u;ps++){
        let seg=segment(p,n,t_push,max_push,push_cell);
        let dt=max(seg.end-t_push,0.0);
        let rho=select(0.0, max(density[u32(seg.cell)],0.0), seg.cell>=0 && u32(seg.cell)<active_tet_count());
        if(rho<1.5){
            let need=max(air_clear-air_dist,0.0);
            if(dt>=need){
                exit_t=t_push+need;
                exit_cell=seg.cell;
                air_dist=air_clear;
                break;
            }
            air_dist+=dt;
            exit_t=seg.end;
            exit_cell=seg.cell;
        } else {
            air_dist=0.0;
            exit_t=seg.end;
            exit_cell=seg.next;
        }
        if(!seg.hit || seg.end>=max_push){break;}
        t_push=seg.end;
        push_cell=seg.next;
    }
    let p_ao=p+n*exit_t;
    var vis_sum=0.0;
    var bent_sum=vec3f(0.0);
    const N_SKY:u32=16u;
    for(var s=0u;s<N_SKY;s++){
        // Clamp cosine-weighted sampling away from ultra-grazing (>58 deg) angles that graze
        // across the local volumetric surface slab on flat walls, doors, and paper.
        let u=((f32(s)+0.5)/f32(N_SKY))*0.72;
        let v=f32(reverseBits(s))*2.3283064365386963e-10;
        let phi=6.28318530718*v+rot;
        let ct=sqrt(max(1.0-u,0.0));
        let st=sqrt(max(u,0.0));
        let dir=normalize(tangent*(cos(phi)*st)+bitangent*(sin(phi)*st)+n*ct);
        var tau=0.0;var t=0.0;var cell=exit_cell;
        for(var step=0u;step<128u;step++){
            let seg=segment(p_ao,dir,t,ao_radius,cell);
            if(seg.cell>=0 && u32(seg.cell)<active_tet_count()){
                let t0=max(t,ao_bias);
                let dt=max(seg.end-t0,0.0);
                if(dt>0.0){
                    let mid=0.5*(t0+seg.end);
                    let u_f=max(1.0-mid/ao_radius,0.0);
                    let falloff=u_f*u_f;
                    tau+=max(density[u32(seg.cell)],0.0)*dt*falloff;
                }
            }
            if(!seg.hit || seg.end>=ao_radius || tau>=12.0){break;}
            t=seg.end;cell=seg.next;
        }
        let trans=select(0.0,exp(-tau),tau<12.0);
        vis_sum+=trans;
        bent_sum+=dir*trans;
    }
    let sky_vis=clamp(0.25+0.75*(vis_sum/f32(N_SKY)),0.0,1.0);
    let bent_len=length(bent_sum);
    let bent=select(n,bent_sum/max(bent_len,1e-8),bent_len>1e-5);
    sky_ao_rw[i]=vec2u(pack2x16float(bent.xy),pack2x16float(vec2f(bent.z,sky_vis)));
}
