__kernel void twice(__global const float *input, __global float *output, uint count) {
    const uint i = (uint)get_global_id(0);
    if (i < count) output[i] = input[i] + input[i];
}
