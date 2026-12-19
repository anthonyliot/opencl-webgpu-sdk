__kernel void seed(__global uint *out, uint first) {
    uint i = get_global_id(0);
    out[i] = first + i;
}
__kernel void combine(__global const uint *a, __global const uint *b, __global uint *out) {
    uint i = get_global_id(0);
    out[i] = a[i] ^ b[i];
}
