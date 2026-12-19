#pragma once
// One definition in the generated entry translation unit (or direct-link
// backend). No WGSL or application registry is embedded in libOpenCL.a.
namespace clwebgpu::gpu {
const char* transferProgram() {
    return R"(
@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<uniform> params: vec4<u32>;
@compute @workgroup_size(64)
fn move_bytes(@builtin(global_invocation_id) id: vec3<u32>,
              @builtin(num_workgroups) groups: vec3<u32>) {
    let last = (params.z - 1u) >> 2u;
    for (var w = (params.y >> 2u) + id.x; w <= last; w += groups.x * 64u) {
        var word = dst[w];
        for (var lane = 0u; lane < 4u; lane++) {
            let p = w * 4u + lane;
            if (p >= params.y && p < params.z) {
                let s = params.x + ((p - params.y) & params.w);
                let octet = (src[s >> 2u] >> ((s & 3u) * 8u)) & 255u;
                let shift = lane * 8u;
                word = (word & ~(255u << shift)) | (octet << shift);
            }
        }
        dst[w] = word;
    }
})";
}
}
