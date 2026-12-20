__kernel void coordinates(__global uint *result, uint first) {
    uint physical = get_global_id(0);
    result[physical] = first + physical;
}
