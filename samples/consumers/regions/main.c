// One source for native and browser. Neither a GPU pointer nor an ABI shim.
#include <CL/cl.h>
#include <stdio.h>
#include <string.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr,"check failed at %d\n",__LINE__); return 1; } } while (0)
#define OK(x) CHECK((x)==CL_SUCCESS)
int main(int argc,char **argv) {
    (void)argc;(void)argv;
    cl_platform_id p;
    cl_device_id d;
    OK(clGetPlatformIDs(1,&p,NULL));
    OK(clGetDeviceIDs(p,CL_DEVICE_TYPE_GPU,1,&d,NULL));
    char name[256];
    OK(clGetDeviceInfo(d,CL_DEVICE_NAME,sizeof name,name,NULL));
    printf("GPU %s\n",name);
    cl_uint alignment;
    OK(clGetDeviceInfo(d,CL_DEVICE_MEM_BASE_ADDR_ALIGN,sizeof alignment,&alignment,NULL));
    printf("base alignment %u bits\n",alignment);
    enum { pitch=65536, length=3*pitch };
    CHECK(alignment&&(8*pitch)%alignment==0);
    cl_context ctx=clCreateContext(NULL,1,&d,NULL,NULL,NULL);
    cl_command_queue q=clCreateCommandQueue(ctx,d,0,NULL),consumer=clCreateCommandQueue(ctx,d,0,NULL);
    static unsigned char expected[length],actual[length];
    unsigned char rows[16],value[4]={1,2,3,4};
    memset(expected,0x51,sizeof expected);
    for(int i=0;i<16;++i)rows[i]=11+i;
    cl_mem whole=clCreateBuffer(ctx,CL_MEM_COPY_HOST_PTR,sizeof expected,expected,NULL);
    cl_buffer_region part={pitch,64};
    cl_mem a=clCreateSubBuffer(whole,0,CL_BUFFER_CREATE_TYPE_REGION,&part,NULL);
    part.origin=2*pitch;
    cl_mem b=clCreateSubBuffer(whole,0,CL_BUFFER_CREATE_TYPE_REGION,&part,NULL);
    CHECK(q&&consumer&&a&&b);
    size_t start[3]={4,0,0},zero[3]={0},shape[3]={8,2,1};
    cl_event wrote,copied;
    OK(clEnqueueWriteBuffer(q,a,CL_FALSE,0,4,value,0,NULL,NULL));
    OK(clEnqueueWriteBufferRect(q,a,CL_FALSE,start,zero,shape,16,0,8,0,rows,0,NULL,&wrote));
    OK(clFlush(q));
    OK(clEnqueueCopyBufferRect(consumer,a,b,start,start,shape,16,0,16,0,1,&wrote,&copied));
    OK(clFlush(consumer));
    OK(clReleaseEvent(wrote));
    OK(clReleaseMemObject(a));
    unsigned char back[16];
    OK(clEnqueueReadBufferRect(q,b,CL_TRUE,start,zero,shape,16,0,8,0,back,1,&copied,NULL));
    CHECK(!memcmp(rows,back,16));
    OK(clReleaseEvent(copied));
    OK(clReleaseMemObject(b));
    OK(clEnqueueReadBuffer(q,whole,CL_TRUE,0,sizeof actual,actual,0,NULL,NULL));
    memcpy(expected+pitch,value,4);
    for(int j=0;j<2;++j)for(int k=1;k<=2;++k)memcpy(expected+pitch*k+4+16*j,rows+8*j,8);
    CHECK(!memcmp(expected,actual,sizeof expected));
    OK(clReleaseMemObject(whole));
    OK(clReleaseCommandQueue(q));
    OK(clReleaseCommandQueue(consumer));
    OK(clReleaseContext(ctx));
    puts("PASS regions 196608");
    return 0;
}
