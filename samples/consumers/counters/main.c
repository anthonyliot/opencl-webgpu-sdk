#include <CL/cl.h>
#include <stdio.h>
#include <string.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "failure on line %d\n", __LINE__); return 1; } } while (0)

int main(int argc, char **argv) {
    cl_platform_id platform;
    cl_device_id device;
    CHECK(!clGetPlatformIDs(1, &platform, NULL));
    CHECK(!clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, NULL));
    char name[256];
    CHECK(!clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof name, name, NULL));
    printf("GPU %s\n", name);
    cl_int err;
    cl_context context = clCreateContext(NULL, 1, &device, NULL, NULL, &err);
    CHECK(!err);
    cl_command_queue queue = clCreateCommandQueue(context, device, 0, &err);
    CHECK(!err);
    cl_device_id selected;
    CHECK(!clGetCommandQueueInfo(queue, CL_QUEUE_DEVICE, sizeof selected, &selected, NULL) && selected == device);

    FILE *file = fopen("kernel.cl", "rb");
    CHECK(file);
    char buf[4096];
    size_t size = fread(buf, 1, sizeof buf, file);
    CHECK(size && feof(file) && !ferror(file) && !fclose(file));
    const char *source = buf;
    cl_program program = clCreateProgramWithSource(context, 1, &source, &size, &err);
    CHECK(!err && !clBuildProgram(program, 1, &device, "", NULL, NULL));
    cl_kernel kernel = clCreateKernel(program, "counters7", &err);
    CHECK(!err && !clReleaseProgram(program));
    size_t bytes;
    CHECK(!clGetKernelInfo(kernel, CL_KERNEL_FUNCTION_NAME, 0, NULL, &bytes) && bytes == sizeof "counters7");
    CHECK(!clGetKernelInfo(kernel, CL_KERNEL_FUNCTION_NAME, sizeof name, name, NULL) && !strcmp(name, "counters7"));
    size_t group[3];
    CHECK(!clGetKernelWorkGroupInfo(kernel, device, CL_KERNEL_COMPILE_WORK_GROUP_SIZE, sizeof group, group, NULL));
    CHECK(group[0] == 8 && group[1] == 1 && group[2] == 1);
    CHECK(!clGetKernelInfo(kernel, CL_KERNEL_ATTRIBUTES, 0, NULL, &bytes) && bytes && bytes <= sizeof name);
    CHECK(clGetKernelInfo(kernel, CL_KERNEL_ATTRIBUTES, bytes-1, name, NULL) == CL_INVALID_VALUE);
    CHECK(!clGetKernelInfo(kernel, CL_KERNEL_ATTRIBUTES, bytes, name, NULL) && name[bytes-1] == 0);
    printf("attributes %s\n", name);

    const size_t n = 64, local = 8;
    cl_uint data[64], first = 0xfffffff0u;
    cl_mem out = clCreateBuffer(context, CL_MEM_WRITE_ONLY, sizeof data, NULL, &err);
    CHECK(!err);
    CHECK(!clSetKernelArg(kernel, 0, sizeof out, &out));
    CHECK(!clSetKernelArg(kernel, 1, sizeof first, &first));
    CHECK(!clEnqueueNDRangeKernel(queue, kernel, 1, NULL, &n, &local, 0, NULL, NULL));
    CHECK(!clReleaseKernel(kernel));
    CHECK(!clEnqueueReadBuffer(queue, out, CL_TRUE, 0, sizeof data, data, 0, NULL, NULL));
    for (cl_uint i=0; i<n; ++i) CHECK(data[i] == (cl_uint)(first+i));
    CHECK(!clReleaseMemObject(out) && !clReleaseCommandQueue(queue) && !clReleaseContext(context));
    puts("PASS counters 64");
    return 0;
}
