__kernel void gain(__global const float *input, __global float *output, float scale) {
    uint i = get_global_id(0);
    output[i] = input[i] * scale;
}
