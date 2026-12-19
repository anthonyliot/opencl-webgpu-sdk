__kernel void update(__global const uint *source, __global uint *dest, uint mask, uint count) {
    uint i = get_global_id(0);
    if (i < count) dest[i] = source[i] ^ mask;
}
