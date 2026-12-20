#include <CL/opencl.hpp>

// Both wrappers retain a borrowed object and release it on return.
extern "C" int verify_cpp(cl_command_queue queue, cl_mem input, cl_mem output) {
    cl::CommandQueue q(queue, true);
    cl::Buffer from(input, true), to(output, true);
    cl_int error;
    auto flags = from.getInfo<CL_MEM_FLAGS>(&error);
    if (error || !(flags & CL_MEM_HOST_WRITE_ONLY)) return 0;
    cl_uint word = 0xdecafbad;
    if (q.enqueueReadBuffer(from, CL_TRUE, 0, sizeof word, &word) != CL_INVALID_OPERATION ||
        word != 0xdecafbad) return 0;
    return q.enqueueWriteBuffer(to, CL_TRUE, 0, sizeof word, &word) == CL_INVALID_OPERATION;
}
