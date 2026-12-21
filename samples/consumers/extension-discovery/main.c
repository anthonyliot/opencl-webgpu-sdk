#define CL_USE_DEPRECATED_OPENCL_1_1_APIS
#include <CL/cl.h>
#include <stdio.h>
#include <string.h>
extern int match_bindings(cl_platform_id, cl_device_id, const char*, const char*, const char*);
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "failure line %d: %s\n", __LINE__, #x); return 1; } } while(0)
#define OK(x) CHECK((x) == CL_SUCCESS)

static int discover(cl_platform_id p, cl_device_id d) {
    char a[4096], b[4096], c[4096];
    size_t pa, db, dc;
    OK(clGetPlatformInfo(p, CL_PLATFORM_EXTENSIONS, 0, NULL, &pa));
    OK(clGetDeviceInfo(d, CL_DEVICE_EXTENSIONS, 0, NULL, &db));
    OK(clGetDeviceInfo(d, CL_DEVICE_BUILT_IN_KERNELS, 0, NULL, &dc));
    CHECK(pa && pa < sizeof a && db && db < sizeof b && dc && dc < sizeof c);
    memset(a, 1, sizeof a); memset(b, 1, sizeof b); memset(c, 1, sizeof c);
    OK(clGetPlatformInfo(p, CL_PLATFORM_EXTENSIONS, pa, a, NULL));
    OK(clGetDeviceInfo(d, CL_DEVICE_EXTENSIONS, db, b, NULL));
    OK(clGetDeviceInfo(d, CL_DEVICE_BUILT_IN_KERNELS, dc, c, NULL));
    CHECK(!a[pa-1] && !b[db-1] && !c[dc-1] && a[pa]==1 && b[db]==1 && c[dc]==1);
    CHECK(match_bindings(p,d,a,b,c));

    cl_device_id parent = d;
    cl_uint count = 0, maximum = ~0u;
    cl_device_affinity_domain affinity = 0;
    cl_platform_id platform = NULL;
    OK(clGetDeviceInfo(d, CL_DEVICE_PLATFORM, sizeof platform, &platform, NULL));
    OK(clGetDeviceInfo(d, CL_DEVICE_PARENT_DEVICE, sizeof parent, &parent, NULL));
    OK(clGetDeviceInfo(d, CL_DEVICE_PARTITION_MAX_SUB_DEVICES, sizeof maximum, &maximum, NULL));
    OK(clGetDeviceInfo(d, CL_DEVICE_PARTITION_AFFINITY_DOMAIN, sizeof affinity, &affinity, NULL));
    OK(clRetainDevice(d));
    OK(clGetDeviceInfo(d, CL_DEVICE_REFERENCE_COUNT, sizeof count, &count, NULL));
    OK(clReleaseDevice(d));
    CHECK(platform == p && count == 1);
#if defined(__APPLE__) && !defined(LOCAL_API_CHECK)
    // M1 Max native OpenCL returns success and the right byte size but
    // sometimes does not write the root's null parent. Confirm this exact
    // discrepancy with a second sentinel before comparing the other queries.
    if (parent != NULL) {
        unsigned char sentinel[sizeof parent], out[sizeof parent];
        memset(sentinel,0xa5,sizeof sentinel);
        memcpy(out,sentinel,sizeof out);
        size_t actual=0;
        OK(clGetDeviceInfo(d, CL_DEVICE_PARENT_DEVICE, sizeof out, out, &actual));
        CHECK(parent == d && actual == sizeof out && !memcmp(sentinel,out,sizeof out));
        puts("Native discrepancy: CL_DEVICE_PARENT_DEVICE left the output unchanged");
    }
#else
    CHECK(parent == NULL);
#endif
    const char absent[] = "clAbsentDiscoveryEntryTEST";
    CHECK(!clGetExtensionFunctionAddressForPlatform(p, absent));
    CHECK(!clGetExtensionFunctionAddress(absent));
    const char gl[] = "clCreateEventFromGLsyncKHR";
    void *for_platform = clGetExtensionFunctionAddressForPlatform(p, gl);
    void *global = clGetExtensionFunctionAddress(gl);
    printf("discovery bytes %zu %zu %zu root %u subdevices %u GL query %d %d\n",
           pa,db,dc,count,maximum,for_platform != NULL,global != NULL);
#if defined(__EMSCRIPTEN__) || defined(LOCAL_API_CHECK)
    CHECK(pa==1 && db==1 && dc==1 && !for_platform && !global && !maximum && !affinity);
    cl_device_partition_property prop = 1;
    OK(clGetDeviceInfo(d, CL_DEVICE_PARTITION_TYPE, sizeof prop, &prop, NULL));
    CHECK(prop==0);
    prop=1;
    OK(clGetDeviceInfo(d, CL_DEVICE_PARTITION_PROPERTIES, sizeof prop, &prop, NULL));
    CHECK(prop==0);
    // Port-only defensive behavior. Never call a returned address or perform
    // core-name, invalid handle or malformed queries on unrelated drivers.
    CHECK(!clGetExtensionFunctionAddressForPlatform(NULL, absent));
    CHECK(!clGetExtensionFunctionAddressForPlatform((cl_platform_id)d, gl));
    CHECK(!clGetExtensionFunctionAddressForPlatform(p, NULL));
    CHECK(!clGetExtensionFunctionAddress(NULL));
    const char *denied[] = {"", "clGetPlatformIDs", "clBuildProgram", "clGetExtensionFunctionAddress",
        "clGetExtensionFunctionAddressForPlatform", "clCreateFromGLBuffer", "clCreateSubDevicesEXT",
        "clIcdGetPlatformIDsKHR", "cl_khr_fp64", "wgpuDeviceDestroy", "main"};
    for (unsigned i=0; i<sizeof denied/sizeof *denied; ++i) {
        CHECK(!clGetExtensionFunctionAddressForPlatform(p, denied[i]));
        CHECK(!clGetExtensionFunctionAddress(denied[i]));
    }
#endif
    return 0;
}

int main(int argc, char** argv) {
    (void)argc; (void)argv;
    cl_platform_id p;
    cl_device_id d;
    cl_int rc;
    OK(clGetPlatformIDs(1, &p, NULL));
    OK(clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 1, &d, NULL));
    char name[256];
    OK(clGetDeviceInfo(d, CL_DEVICE_NAME, sizeof name, name, NULL));
    printf("GPU %s\n",name);
    CHECK(!discover(p,d));
    cl_context context = clCreateContext(NULL,1,&d,NULL,NULL,&rc);
    OK(rc);
    cl_command_queue queue = clCreateCommandQueue(context, d, 0, &rc);
    OK(rc);
    cl_uint data[64], copy[64] = {0};
    for (unsigned i=0; i<64; ++i) data[i]=i*37+7;
    cl_mem m = clCreateBuffer(context, CL_MEM_READ_WRITE, sizeof data, NULL, &rc);
    OK(rc);
    cl_event ready = NULL;
    OK(clEnqueueWriteBuffer(queue,m,CL_FALSE,0,sizeof data,data,0,NULL,&ready));
    CHECK(!discover(p,d));
    OK(clEnqueueReadBuffer(queue,m,CL_TRUE,0,sizeof copy,copy,1,&ready,NULL));
    CHECK(!memcmp(data,copy,sizeof copy));
    OK(clReleaseEvent(ready));
    OK(clReleaseMemObject(m));
    OK(clReleaseCommandQueue(queue));
    OK(clReleaseContext(context));
    CHECK(!discover(p,d));
    puts("PASS C and CLHPP extension discovery, root metadata and 64 buffer words");
    return 0;
}
