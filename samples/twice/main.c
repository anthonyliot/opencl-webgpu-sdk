#ifdef __APPLE__
#define CL_SILENCE_DEPRECATION
#include <OpenCL/opencl.h>
#else
#ifndef CL_TARGET_OPENCL_VERSION
#define CL_TARGET_OPENCL_VERSION 120
#endif
#include <CL/cl.h>
#endif
#include <stdio.h>
#include <string.h>

#define CHECK(call) do { cl_int rc = (call); if (rc != CL_SUCCESS) { \
    fprintf(stderr, "%s failed (%d)\n", #call, rc); goto cleanup; } } while (0)
#define DROP(obj, fn) do { if ((obj) && fn(obj) != CL_SUCCESS) ok = 0; } while (0)

static int rejected(cl_program p, cl_device_id d, const char *options, cl_int expected) {
    char log[512];
    cl_int status = clBuildProgram(p, 1, &d, options, NULL, NULL);
    if (status != expected || clGetProgramBuildInfo(p, d, CL_PROGRAM_BUILD_LOG,
            sizeof log, log, NULL) != CL_SUCCESS || !log[0]) return 0;
    printf("rejected %d %s\n", status, log);
    return 1;
}

int main(int argc, char **argv) {
    (void)argc;
    (void)argv;
    enum { lanes = 64 };
    const size_t global = lanes, local = 1;
    const cl_uint counts[] = {0, 1, 17, 64};
    cl_float input[lanes], output[lanes];
    char source[4096], device[256], vendor[256];
    const char *text = source;
    FILE *file = fopen("twice.cl", "rb");
    if (!file) { perror("twice.cl"); return 1; }
    size_t length = fread(source, 1, sizeof source - 1, file);
    int ok = 0, complete = feof(file) && !ferror(file);
    if (fclose(file) || !length || !complete) return 1;

    cl_platform_id platform;
    cl_device_id d;
    cl_int err;
    cl_bool compiler;
    cl_context ctx = NULL;
    cl_command_queue q = NULL;
    cl_program program = NULL, altered = NULL;
    cl_mem in = NULL, out = NULL;
    cl_kernel kernel = NULL;
    cl_event event = NULL;
    CHECK(clGetPlatformIDs(1, &platform, NULL));
    CHECK(clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &d, NULL));
    CHECK(clGetDeviceInfo(d, CL_DEVICE_NAME, sizeof device, device, NULL));
    CHECK(clGetDeviceInfo(d, CL_DEVICE_VENDOR, sizeof vendor, vendor, NULL));
    CHECK(clGetDeviceInfo(d, CL_DEVICE_COMPILER_AVAILABLE, sizeof compiler, &compiler, NULL));
    printf("GPU %s / %s compiler=%u\n", vendor, device, compiler);
    ctx = clCreateContext(NULL, 1, &d, NULL, NULL, &err);
    CHECK(err);
    q = clCreateCommandQueue(ctx, d, 0, &err);
    CHECK(err);
    program = clCreateProgramWithSource(ctx, 1, &text, &length, &err);
    CHECK(err);
    if (!compiler) {
        source[length] = ' ';
        size_t longer = length + 1;
        altered = clCreateProgramWithSource(ctx, 1, &text, &longer, &err);
        CHECK(err);
        if (!rejected(altered, d, "", CL_BUILD_PROGRAM_FAILURE) ||
            !rejected(program, d, "-DOTHER", CL_INVALID_BUILD_OPTIONS)) goto cleanup;
    }
    err = clBuildProgram(program, 1, &d, "", NULL, NULL);
    if (err != CL_SUCCESS) {
        char log[1024];
        if (clGetProgramBuildInfo(program, d, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL) == CL_SUCCESS)
            fprintf(stderr, "build %d %s\n", err, log);
        goto cleanup;
    }
    kernel = clCreateKernel(program, "twice", &err);
    CHECK(err);
    for (int i = 0; i < lanes; ++i) input[i] = (cl_float)(i - 31);
    in = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof input, input, &err);
    CHECK(err);
    out = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, sizeof output, NULL, &err);
    CHECK(err);
    CHECK(clSetKernelArg(kernel, 0, sizeof in, &in));
    CHECK(clSetKernelArg(kernel, 1, sizeof out, &out));
    if (!compiler && clSetKernelArg(kernel, 2, 1, counts) != CL_INVALID_ARG_SIZE) goto cleanup;
    for (size_t t = 0; t < sizeof counts / sizeof counts[0]; ++t) {
        for (int i = 0; i < lanes; ++i) output[i] = -777;
        CHECK(clEnqueueWriteBuffer(q, out, CL_TRUE, 0, sizeof output, output, 0, NULL, NULL));
        CHECK(clSetKernelArg(kernel, 2, sizeof counts[t], &counts[t]));
        CHECK(clEnqueueNDRangeKernel(q, kernel, 1, NULL, &global, &local, 0, NULL, &event));
        CHECK(clEnqueueReadBuffer(q, out, CL_TRUE, 0, sizeof output, output, 1, &event, NULL));
        cl_int state;
        CHECK(clGetEventInfo(event, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof state, &state, NULL));
        if (state != CL_COMPLETE) goto cleanup;
        CHECK(clReleaseEvent(event));
        event = NULL;
        for (int i = 0; i < lanes; ++i)
            if (output[i] != ((cl_uint)i < counts[t] ? 2 * (i - 31) : -777)) goto cleanup;
        printf("count %u", counts[t]);
        for (int i = 0; i < lanes; ++i) printf(" %d", (int)output[i]);
        puts("");
    }
    CHECK(clFinish(q));
    ok = 1;
cleanup:
    DROP(event, clReleaseEvent);
    DROP(out, clReleaseMemObject);
    DROP(in, clReleaseMemObject);
    DROP(kernel, clReleaseKernel);
    DROP(altered, clReleaseProgram);
    DROP(program, clReleaseProgram);
    DROP(q, clReleaseCommandQueue);
    DROP(ctx, clReleaseContext);
    puts(ok ? "PASS 256" : "FAIL");
    return ok ? 0 : 1;
}
