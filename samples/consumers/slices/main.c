// The application, rather than the OpenCL runtime, splits one logical range.
// Each dispatch owns a distinct local output prefix. The host checks all IDs
// against a flat counter and a separately derived group-and-lane sequence.
#include <CL/cl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "failed line %d: %s\n", __LINE__, #x); return 1; } } while (0)
#define OK(x) do { cl_int rc=(x); if(rc!=CL_SUCCESS){ fprintf(stderr,"%s returned %d\n",#x,(int)rc); return 1; } } while (0)
enum { WIDTH=8, CANARY=4, MAX_SLICES=4, LIMIT=65535 };
typedef struct { uint64_t base, count; } Range;
static int valid(uint64_t total, uint64_t cap, uint64_t index, Range proposed) {
    if(total==0 || total>UINT32_MAX || total%WIDTH || !cap || cap>LIMIT)return 0;
    const uint64_t groups=total/WIDTH;
    if(index>(groups-1)/cap)return 0;
    const uint64_t offset=index*cap*WIDTH;
    const uint64_t n=total-offset<cap*WIDTH?total-offset:cap*WIDTH;
    return proposed.base==offset && proposed.count==n;
}
static int bad_plans(void) {
    const Range tail={48,8};
    CHECK(valid(56,3,2,tail));
    CHECK(!valid(56,3,1,tail));
    CHECK(!valid(56,3,2,(Range){24,8})); // gap or duplicate
    CHECK(!valid(56,3,2,(Range){48,24})); // padded final group
    CHECK(!valid(56,3,2,(Range){(1ull<<32)+48,8}));
    CHECK(!valid(56,3,(1ull<<32)+2,tail));
    CHECK(!valid(56,3,UINT64_MAX,tail));
    CHECK(!valid(56,0,2,tail));
    CHECK(!valid(56,LIMIT+1,0,(Range){0,56}));
    CHECK(!valid(57,3,2,tail));
    CHECK(!valid(1ull<<32,3,2,tail));
    CHECK(!valid(0,3,2,tail));
    puts("PASS 11 malformed host plans rejected");
    return 0;
}
static int slices(cl_context ctx,cl_command_queue q,cl_kernel k,uint64_t total,
                  uint64_t cap,uint64_t start) {
    const size_t local=WIDTH;
    Range ranges[MAX_SLICES];
    cl_uint *data[MAX_SLICES];
    cl_mem buffers[MAX_SLICES];
    cl_event run[MAX_SLICES],read[MAX_SLICES];
    const cl_uint guard[CANARY]={0x3158AC80u,0x10243765u,0xDEADBEEFu,0xFFEEDDCCu};
    cl_uint num=0;
    cl_int err;
    CHECK(start<=total && start%WIDTH==0);
    const uint64_t span=cap*WIDTH;
    CHECK(span && start%span==0);
    for(uint64_t first=start;first<total;first+=span) {
        const Range r={first,first+span>total?total-first:span};
        CHECK(num<MAX_SLICES && valid(total,cap,first/span,r));
        ranges[num]=r;
        const size_t bytes=(r.count+CANARY)*sizeof(cl_uint);
        data[num]=malloc(bytes);CHECK(data[num]);
        buffers[num]=clCreateBuffer(ctx,CL_MEM_READ_WRITE,bytes,NULL,&err);
        CHECK(buffers[num]&&!err);
        OK(clEnqueueWriteBuffer(q,buffers[num],CL_TRUE,4*r.count,sizeof guard,guard,0,NULL,NULL));
        ++num;
    }
    for(cl_uint i=0;i<num;i++) {
        const cl_uint base=(cl_uint)ranges[i].base;
        const size_t n=(size_t)ranges[i].count;
        OK(clSetKernelArg(k,0,sizeof(cl_mem),&buffers[i]));
        OK(clSetKernelArg(k,1,sizeof base,&base));
        OK(clEnqueueNDRangeKernel(q,k,1,NULL,&n,&local,0,NULL,&run[i]));
    }
    // No wait between launches. A later argument mutation must never alter
    // any queued slice. It is never launched with this invalid base.
    const cl_uint poison=UINT32_MAX;
    OK(clSetKernelArg(k,1,sizeof poison,&poison));
    for(cl_uint i=0;i<num;i++) {
        OK(clEnqueueReadBuffer(q,buffers[i],CL_FALSE,0,4*(ranges[i].count+CANARY),
                               data[i],1,&run[i],&read[i]));
        OK(clReleaseEvent(run[i]));
        OK(clReleaseMemObject(buffers[i]));
    }
    OK(clWaitForEvents(num,read));
    uint64_t expected=start;
    for(cl_uint i=0;i<num;i++) {
        cl_int status=-1;
        OK(clGetEventInfo(read[i],CL_EVENT_COMMAND_EXECUTION_STATUS,sizeof status,&status,NULL));
        CHECK(status==CL_COMPLETE);
        OK(clReleaseEvent(read[i]));
        for(size_t j=0;j<ranges[i].count;j++,expected++) {
            const cl_uint word=data[i][j];
            CHECK(word==expected);
            CHECK(word/WIDTH==ranges[i].base/WIDTH+j/WIDTH && word%WIDTH==j%WIDTH);
        }
        CHECK(!memcmp(data[i]+ranges[i].count,guard,sizeof guard));free(data[i]);
    }
    CHECK(expected==total);
    printf("PASS [%llu,%llu) slices %u last %llu guards %u\n",
        (unsigned long long)start,(unsigned long long)expected,num,
        (unsigned long long)(expected-1),num*CANARY);
    return 0;
}
static int runtime_limits(cl_context ctx,cl_command_queue q,cl_kernel k) {
    const size_t width=WIDTH,off=8,tooMany=(LIMIT+1)*WIDTH;
    const cl_uint zero=0;
    cl_int err;
    cl_mem a=clCreateBuffer(ctx,CL_MEM_READ_WRITE,4*tooMany,NULL,&err);
    CHECK(a&&!err);OK(clSetKernelArg(k,0,sizeof a,&a));OK(clSetKernelArg(k,1,sizeof zero,&zero));
    err=clEnqueueNDRangeKernel(q,k,1,&off,&width,&width,0,NULL,NULL);
#ifdef __EMSCRIPTEN__
    CHECK(err==CL_INVALID_GLOBAL_OFFSET);
    CHECK(clEnqueueNDRangeKernel(q,k,1,NULL,&tooMany,&width,0,NULL,NULL)==CL_INVALID_GLOBAL_WORK_SIZE);
    cl_mem shortOut=clCreateBuffer(ctx,CL_MEM_READ_WRITE,4*(WIDTH-1),NULL,&err);
    CHECK(shortOut&&!err);
    OK(clSetKernelArg(k,0,sizeof shortOut,&shortOut));
    CHECK(clEnqueueNDRangeKernel(q,k,1,NULL,&width,&width,0,NULL,NULL)==CL_INVALID_GLOBAL_WORK_SIZE);
    OK(clReleaseMemObject(shortOut));
    puts("PASS port rejects nonzero offset, 65536 groups and short output");
#else
    CHECK(err==CL_SUCCESS);
    cl_uint words[WIDTH];
    OK(clEnqueueReadBuffer(q,a,CL_TRUE,off*4,sizeof words,words,0,NULL,NULL));
    for(unsigned i=0;i<WIDTH;i++)CHECK(words[i]==off+i);
    OK(clEnqueueNDRangeKernel(q,k,1,NULL,&tooMany,&width,0,NULL,NULL));
    OK(clEnqueueReadBuffer(q,a,CL_TRUE,(tooMany-WIDTH)*4,sizeof words,words,0,NULL,NULL));
    for(unsigned i=0;i<WIDTH;i++)CHECK(words[i]==tooMany-WIDTH+i);
    puts("PASS native offset and 65536 groups");
#endif
    OK(clReleaseMemObject(a));return 0;
}
int main(int argc,char** argv) {
    CHECK(!bad_plans());
    cl_device_id dev;
    OK(clGetDeviceIDs(NULL,CL_DEVICE_TYPE_GPU,1,&dev,NULL));
    char name[256];
    OK(clGetDeviceInfo(dev,CL_DEVICE_NAME,sizeof name,name,NULL));printf("GPU %s\n",name);
    cl_int err;
    cl_context ctx=clCreateContext(NULL,1,&dev,NULL,NULL,&err);CHECK(ctx&&!err);
    cl_command_queue q=clCreateCommandQueue(ctx,dev,0,&err);CHECK(q&&!err);
    FILE *f=fopen("ids.cl","rb"); CHECK(f);
    char buf[2048]; const size_t size=fread(buf,1,sizeof buf,f);
    CHECK(size&&feof(f)&&!ferror(f)&&!fclose(f));
    const char *source=buf;
    cl_program p=clCreateProgramWithSource(ctx,1,&source,&size,&err);CHECK(p&&!err);
    OK(clBuildProgram(p,1,&dev,"",NULL,NULL));
    cl_kernel k=clCreateKernel(p,"coordinates",&err);CHECK(k&&!err);
    CHECK(!runtime_limits(ctx,q,k));
    CHECK(!slices(ctx,q,k,56,3,0));
    CHECK(!slices(ctx,q,k,524304,32768,0));
    const uint64_t limit=UINT32_MAX-7,span=LIMIT*WIDTH;
    CHECK(!slices(ctx,q,k,limit,LIMIT,limit/span*span));
    OK(clFinish(q));OK(clReleaseKernel(k));OK(clReleaseProgram(p));
    OK(clReleaseCommandQueue(q));OK(clReleaseContext(ctx));
    puts("PASS explicit bases, mutation, events and release");
    return 0;
}
