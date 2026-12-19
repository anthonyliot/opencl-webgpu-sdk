__attribute__((reqd_work_group_size(8, 1, 1)))
__kernel void counters7(__global uint *values, uint first) {
    uint i = get_global_id(0);
    values[i] = first + i;
}
