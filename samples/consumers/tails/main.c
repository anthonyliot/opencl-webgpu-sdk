#include <CL/cl.h>
#include <stdio.h>
#include <string.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "failure on line %d\n", __LINE__); return 1; } } while (0)

int main(int argc, char **argv) {
    cl_device_id device;
    CHECK(!clGetDeviceIDs(NULL, CL_DEVICE_TYPE_GPU, 1, &device, NULL));
    char name[256];
    CHECK(!clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof name, name, NULL));
    printf("GPU %s\n", name);
    cl_int e;
    cl_context context = clCreateContext(NULL, 1, &device, NULL, NULL, &e);
    CHECK(!e);
    cl_command_queue q = clCreateCommandQueue(context, device, 0, &e);
    CHECK(!e);
    char text[1024];
    FILE *f = fopen("kernel.cl", "rb");
    CHECK(f);
    size_t bytes = fread(text, 1, sizeof text, f);
    CHECK(bytes && feof(f) && !ferror(f) && !fclose(f));
    const char *parts[] = {text, text+10};
    const size_t lengths[] = {10, bytes-10};
    cl_program p = clCreateProgramWithSource(context, 2, parts, lengths, &e);
    CHECK(!e && !clBuildProgram(p, 1, &device, "", NULL, NULL));
    cl_kernel k = clCreateKernel(p, "update", &e);
    CHECK(!e);
    char attributes[4] = "bad";
    CHECK(!clGetKernelInfo(k, CL_KERNEL_ATTRIBUTES, sizeof attributes, attributes, &bytes));
    CHECK(!attributes[0] && bytes == 1);
    cl_uint input[48], result[48], mask = 0x51a3u, count = 37;
    for (unsigned i=0; i<48; ++i) { input[i] = 137u*i; result[i] = 0xdeadbeefu; }
    cl_mem a = clCreateBuffer(context, CL_MEM_READ_ONLY, sizeof input, NULL, &e);
    CHECK(!e);
    cl_mem b = clCreateBuffer(context, CL_MEM_WRITE_ONLY | CL_MEM_COPY_HOST_PTR, sizeof result, result, &e);
    CHECK(!e);
    cl_mem_flags flags;
    CHECK(!clGetMemObjectInfo(b, CL_MEM_FLAGS, sizeof flags, &flags, NULL));
    CHECK(flags == (CL_MEM_WRITE_ONLY | CL_MEM_COPY_HOST_PTR));
    cl_event write, run, read;
    CHECK(!clEnqueueWriteBuffer(q, a, CL_FALSE, 0, sizeof input, input, 0, NULL, &write));
    CHECK(!clSetKernelArg(k, 0, sizeof a, &a) && !clSetKernelArg(k, 1, sizeof b, &b));
    CHECK(!clSetKernelArg(k, 2, sizeof mask, &mask) && !clSetKernelArg(k, 3, sizeof count, &count));
    const size_t size = 48;
    CHECK(!clEnqueueNDRangeKernel(q, k, 1, NULL, &size, NULL, 1, &write, &run));
    CHECK(!clEnqueueReadBuffer(q, b, CL_FALSE, 0, sizeof result, result, 1, &run, &read));
    CHECK(!clReleaseMemObject(a) && !clReleaseMemObject(b) && !clReleaseKernel(k) && !clReleaseProgram(p));
    CHECK(!clWaitForEvents(1, &read));
    for (unsigned i=0; i<size; ++i) CHECK(result[i] == (i<count ? (input[i]^mask) : 0xdeadbeefu));
    CHECK(!clReleaseEvent(write) && !clReleaseEvent(run) && !clReleaseEvent(read));
    CHECK(!clReleaseCommandQueue(q) && !clReleaseContext(context));
    puts("PASS tails 48");
    return 0;
}
