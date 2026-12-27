// Standalone public-header C client. Native runs cover defined, portable
// behavior. The SDK-only branch probes stricter conflict and wait policies.
#include <CL/cl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(e) do { if (!(e)) { fprintf(stderr,"splice %d %s\n",__LINE__,#e); exit(2); } } while (0)
#define OK(x) CHECK((x)==CL_SUCCESS)
#if defined(__EMSCRIPTEN__) || defined(JOINT_PRIVATE)
#define RESTRICTED_CHECKS 1
#else
#define RESTRICTED_CHECKS 0
#endif

#if RESTRICTED_CHECKS
static cl_uint maps(cl_mem m) {
    cl_uint n = 999;
    OK(clGetMemObjectInfo(m, CL_MEM_MAP_COUNT, sizeof n, &n, NULL));
    return n;
}
static void rejected(cl_command_queue peer, cl_mem parent, cl_mem alias, cl_mem owner,
                     void *ptr, cl_event sentinel, int consumed) {
    cl_int err;
    cl_uint dst = 77, src = 33;
    cl_event out = sentinel;
    CHECK(!clEnqueueMapBuffer(peer,parent,CL_FALSE,CL_MAP_READ,272,4,0,NULL,&out,&err));
    CHECK(err==CL_INVALID_OPERATION && out==sentinel);
    CHECK(clEnqueueReadBuffer(peer,alias,CL_FALSE,16,4,&dst,0,NULL,&out)==CL_INVALID_OPERATION);
    CHECK(clEnqueueWriteBuffer(peer,parent,CL_FALSE,268,8,(cl_uint[]){src,src},0,NULL,&out)==CL_INVALID_OPERATION);
    CHECK(clEnqueueFillBuffer(peer,alias,&src,4,140,8,0,NULL,&out)==CL_INVALID_OPERATION);
    CHECK(dst==77 && out==sentinel);
    CHECK(clEnqueueUnmapMemObject(peer,alias,ptr,0,NULL,&out)==CL_INVALID_VALUE);
    CHECK(clEnqueueUnmapMemObject(peer,owner,ptr,0,NULL,&out)==
          (consumed ? CL_INVALID_VALUE : CL_INVALID_OPERATION));
    CHECK(out==sentinel && maps(alias)==0 && maps(owner)==(consumed ? 0u : 1u));
}
#endif

static void wait_for(cl_event e, cl_command_type type, cl_command_queue q) {
    cl_command_type command;
    cl_command_queue actual;
    cl_int state;
    OK(clWaitForEvents(1,&e));
    OK(clGetEventInfo(e,CL_EVENT_COMMAND_TYPE,sizeof command,&command,NULL));
    OK(clGetEventInfo(e,CL_EVENT_COMMAND_QUEUE,sizeof actual,&actual,NULL));
    OK(clGetEventInfo(e,CL_EVENT_COMMAND_EXECUTION_STATUS,sizeof state,&state,NULL));
    CHECK(command==type && actual==q && state==CL_COMPLETE);
    OK(clReleaseEvent(e));
}
int main(int argc, char **argv) {
    (void)argc; (void)argv;
    cl_platform_id platform;
    cl_device_id dev;
    cl_int err;
    OK(clGetPlatformIDs(1,&platform,NULL));
    OK(clGetDeviceIDs(platform,CL_DEVICE_TYPE_GPU,1,&dev,NULL));
    cl_context c=clCreateContext(NULL,1,&dev,NULL,NULL,&err); OK(err);
    cl_command_queue a=clCreateCommandQueue(c,dev,0,&err); OK(err);
    cl_command_queue b=clCreateCommandQueue(c,dev,0,&err); OK(err);
    cl_uint expected[256], observed[256], hash=2166136261u;
    for (size_t i=0;i<256;++i) expected[i]=0xc1ae8341u ^ (cl_uint)i*577u;
    cl_mem root=clCreateBuffer(c,CL_MEM_READ_WRITE|CL_MEM_COPY_HOST_PTR,sizeof expected,expected,&err); OK(err);
    cl_buffer_region part={256,256};
    cl_mem view=clCreateSubBuffer(root,0,CL_BUFFER_CREATE_TYPE_REGION,&part,&err); OK(err);
#if RESTRICTED_CHECKS
    cl_mem twin=clCreateSubBuffer(root,0,CL_BUFFER_CREATE_TYPE_REGION,&part,&err); OK(err);
#endif
    for (unsigned i=0;i<6;++i) {
        cl_map_flags mode=i%2 ? CL_MAP_WRITE_INVALIDATE_REGION : (CL_MAP_READ|CL_MAP_WRITE);
        cl_event map,unmap;
        cl_event start=clCreateUserEvent(c,&err); OK(err);
        cl_event stop=clCreateUserEvent(c,&err); OK(err);
        cl_uint *p=clEnqueueMapBuffer(a,view,CL_FALSE,mode,16,128,1,&start,&map,&err);
        CHECK(!err && p);
#if RESTRICTED_CHECKS
        rejected(b,root,twin,view,p,start,0);
        CHECK(clWaitForEvents(1,&map)==CL_INVALID_OPERATION);
        // Touch the two immediately adjacent words on a different queue.
        cl_uint left=0,right=0;
        OK(clEnqueueReadBuffer(b,root,CL_TRUE,268,4,&left,0,NULL,NULL));
        OK(clEnqueueReadBuffer(b,twin,CL_TRUE,144,4,&right,0,NULL,NULL));
        CHECK(left==expected[67] && right==expected[100]);
#endif
        OK(clSetUserEventStatus(start,CL_COMPLETE));
        OK(clReleaseEvent(start));
        wait_for(map,CL_COMMAND_MAP_BUFFER,a);
        for (unsigned j=0;j<32;++j) {
            if (!(i%2)) CHECK(p[j]==expected[j+68]);
            p[j]=expected[j+68]^=(j*313u+i+3u);
        }
        OK(clEnqueueUnmapMemObject(b,view,p,1,&stop,&unmap));
#if RESTRICTED_CHECKS
        rejected(a,root,twin,view,p,stop,1);
        CHECK(clFinish(b)==CL_INVALID_OPERATION);
#endif
        OK(clSetUserEventStatus(stop,CL_COMPLETE));
        OK(clReleaseEvent(stop));
        wait_for(unmap,CL_COMMAND_UNMAP_MEM_OBJECT,b);
        OK(clEnqueueReadBuffer(a,root,CL_TRUE,0,sizeof observed,observed,0,NULL,NULL));
        CHECK(memcmp(expected,observed,sizeof expected)==0);
        for(unsigned j=0;j<256;++j) hash=(hash^observed[j])*16777619u;
    }
#if RESTRICTED_CHECKS
    OK(clReleaseMemObject(twin));
#endif
    OK(clReleaseMemObject(view)); OK(clReleaseMemObject(root));
    OK(clFinish(a)); OK(clFinish(b));
    OK(clReleaseCommandQueue(a)); OK(clReleaseCommandQueue(b)); OK(clReleaseContext(c));
    printf("splice PASS words=1536 hash=%08x sdk=%d\n",hash,RESTRICTED_CHECKS);
    return 0;
}
