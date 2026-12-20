#include <CL/cl.h>
#include <stdio.h>
#include <string.h>
extern int verify_cpp(cl_command_queue, cl_mem, cl_mem);
#define TEST(x) do { if (!(x)) { fprintf(stderr, "line %d: %s\n", __LINE__, #x); return 1; } } while (0)
#define OK(x) TEST((x) == CL_SUCCESS)

int main(int argc, char **argv) {
    (void)argc; (void)argv;
    cl_platform_id p;
    cl_device_id d;
    cl_int rc;
    char name[256];
    OK(clGetPlatformIDs(1, &p, NULL));
    OK(clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 1, &d, NULL));
    OK(clGetDeviceInfo(d, CL_DEVICE_NAME, sizeof name, name, NULL));
    printf("Device %s\n", name);
    cl_context ctx = clCreateContext(NULL, 1, &d, NULL, NULL, &rc);
    OK(rc);
    cl_command_queue q = clCreateCommandQueue(ctx, d, 0, &rc);
    OK(rc);
    cl_uint data[64], out[64] = {0};
    for (unsigned i=0; i<64; ++i) data[i] = i*13u + 9;
    const cl_mem_flags host[] = {CL_MEM_HOST_READ_ONLY, CL_MEM_HOST_WRITE_ONLY, CL_MEM_HOST_NO_ACCESS};
    for (int i=0;i<3;++i) {
        cl_mem bad = clCreateBuffer(ctx, host[i] | host[(i+1)%3], sizeof data, NULL, &rc);
#if defined(__APPLE__) && !defined(__EMSCRIPTEN__)
        // The native M1 Max accepts these incompatible flags. Record the
        // discrepancy and retire the object. Enforce rejection in our port.
        if (bad && rc == CL_SUCCESS) {
            printf("Native discrepancy: accepted incompatible host flags pair %d\n", i);
            OK(clReleaseMemObject(bad));
            continue;
        }
#endif
        TEST(!bad && rc==CL_INVALID_VALUE);
    }
    cl_mem src = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_HOST_WRITE_ONLY, sizeof data, NULL, &rc);
    OK(rc);
    cl_mem dst = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY | CL_MEM_HOST_READ_ONLY, sizeof data, NULL, &rc);
    OK(rc);
    cl_mem root = clCreateBuffer(ctx, CL_MEM_HOST_NO_ACCESS | CL_MEM_COPY_HOST_PTR, sizeof data, data, &rc);
    OK(rc);
    cl_buffer_region region = {0, sizeof data};
    cl_mem tmp = clCreateSubBuffer(root, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &region, &rc);
    OK(rc);
    cl_mem_flags flags;
    OK(clGetMemObjectInfo(tmp, CL_MEM_FLAGS, sizeof flags, &flags, NULL));
    TEST(flags & CL_MEM_HOST_NO_ACCESS);
    cl_mem bad = clCreateSubBuffer(root, CL_MEM_HOST_READ_ONLY, CL_BUFFER_CREATE_TYPE_REGION, &region, &rc);
    TEST(!bad && rc==CL_INVALID_VALUE);
    OK(clReleaseMemObject(root));
    TEST(verify_cpp(q,src,dst));
    cl_uint poison=0x13579bdu;
    const size_t start[3]={0}, shape[3]={4,1,1};
    TEST(clEnqueueReadBuffer(q,tmp,CL_FALSE,0,4,out,0,NULL,NULL)==CL_INVALID_OPERATION);
    TEST(clEnqueueWriteBuffer(q,tmp,CL_FALSE,0,4,&poison,0,NULL,NULL)==CL_INVALID_OPERATION);
    TEST(clEnqueueReadBufferRect(q,src,CL_TRUE,start,start,shape,0,0,0,0,out,0,NULL,NULL)==CL_INVALID_OPERATION);
    TEST(clEnqueueWriteBufferRect(q,dst,CL_TRUE,start,start,shape,0,0,0,0,&poison,0,NULL,NULL)==CL_INVALID_OPERATION);
    TEST(!out[0]);
    // Host restrictions cannot suppress device copies. Release owners before readback.
    cl_event write, first, second;
    OK(clEnqueueWriteBuffer(q,src,CL_FALSE,0,sizeof data,data,0,NULL,&write));
    OK(clEnqueueCopyBuffer(q,src,tmp,0,0,sizeof data,1,&write,&first));
    OK(clReleaseMemObject(src));
    OK(clReleaseEvent(write));
    const size_t rows[3]={32,8,1};
    OK(clEnqueueCopyBufferRect(q,tmp,dst,start,start,rows,0,0,0,0,1,&first,&second));
    OK(clReleaseMemObject(tmp));
    OK(clReleaseEvent(first));
    TEST(clEnqueueWriteBuffer(q,dst,CL_FALSE,0,4,&poison,0,NULL,NULL)==CL_INVALID_OPERATION);
    OK(clEnqueueReadBufferRect(q,dst,CL_TRUE,start,start,rows,0,0,0,0,out,1,&second,NULL));
    TEST(!memcmp(out,data,sizeof data));
    OK(clReleaseEvent(second));
    OK(clReleaseMemObject(dst));
    OK(clReleaseCommandQueue(q));
    OK(clReleaseContext(ctx));
    puts("PASS C and CLHPP host access, 64 buffer words");
    return 0;
}
