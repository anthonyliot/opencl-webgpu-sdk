// Enumerate once per independent argument set. Entry order is deliberately unspecified.
#include <CL/cl.h>
#include <stdio.h>
#include <string.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "failure at line %d\n", __LINE__); return 1; } } while (0)
#define OK(x) CHECK((x) == CL_SUCCESS)

// Exercise the source-level selectors independently of compiler reflection.
// Native drivers may return information even without the optional flag.
static int inspect(cl_kernel k, int combine, int request) {
    const cl_kernel_arg_info keys[] = {CL_KERNEL_ARG_ADDRESS_QUALIFIER,
        CL_KERNEL_ARG_ACCESS_QUALIFIER,CL_KERNEL_ARG_TYPE_QUALIFIER,
        CL_KERNEL_ARG_TYPE_NAME,CL_KERNEL_ARG_NAME};
    const char *names[] = {combine?"a":"out",combine?"b":"first","out"};
    unsigned available=0,unavailable=0;
    for (cl_uint i=0;i<(combine?3u:2u);++i) {
        int scalar=!combine && i==1;
        for (size_t j=0;j<sizeof keys/sizeof keys[0];++j) {
            union {
                cl_kernel_arg_address_qualifier address;
                cl_kernel_arg_access_qualifier access;
                cl_kernel_arg_type_qualifier type;
                char text[128];
            } v;
            memset(&v,0xa5,sizeof v);
            size_t need=999,actual=999;
            cl_int sizeStatus=clGetKernelArgInfo(k,i,keys[j],0,NULL,&need);
            cl_int e=clGetKernelArgInfo(k,i,keys[j],sizeof v,&v,&actual);
#ifdef __EMSCRIPTEN__
            if (!request) {
                CHECK(e==CL_KERNEL_ARG_INFO_NOT_AVAILABLE && need==999 && actual==999);
                for(size_t b=0;b<sizeof v;++b) CHECK(((unsigned char*)&v)[b]==0xa5);
            }
#endif
            CHECK(e==sizeStatus);
            if(e==CL_KERNEL_ARG_INFO_NOT_AVAILABLE && !request){++unavailable;continue;}
            OK(e);
            CHECK(need==actual && need>0 && need<=sizeof v);
            if (request) {
                union { cl_ulong pad; unsigned char bytes[128]; } guard;
                memset(&guard,0x5a,sizeof guard);
                CHECK(clGetKernelArgInfo(k,i,keys[j],need-1,&guard,NULL)==CL_INVALID_VALUE);
                for(size_t b=0;b<sizeof guard;++b) CHECK(guard.bytes[b]==0x5a);
                OK(clGetKernelArgInfo(k,i,keys[j],need,&guard,NULL));
                CHECK(!memcmp(&guard,&v,need));
            }
            int match;
            if(j==0) match=need==sizeof v.address && v.address==
                (scalar?CL_KERNEL_ARG_ADDRESS_PRIVATE:CL_KERNEL_ARG_ADDRESS_GLOBAL);
            else if(j==1) match=need==sizeof v.access && v.access==CL_KERNEL_ARG_ACCESS_NONE;
            else if(j==2) match=need==sizeof v.type && v.type==
                (combine&&i<2?CL_KERNEL_ARG_TYPE_CONST:CL_KERNEL_ARG_TYPE_NONE);
            else {
                CHECK(v.text[need-1]==0);
                const char *type=scalar?"uint":"uint*";
                match=!strcmp(v.text,j==3?type:names[i]);
            }
            if (!match) {
                printf("MISMATCH %s[%u] key=%u value=%s\n",combine?"combine":"seed",
                       i,keys[j],j>=3?v.text:"qualifier");
                // Keep empty-option native metadata discrepancies separate from
                // the memory/dispatch result. Require exact opt-in metadata.
                CHECK(!request);
            }
            ++available;
        }
    }
    printf("arg-info %s option=%d available=%u unavailable=%u\n",
           combine?"combine":"seed",request,available,unavailable);
    return 0;
}

int main(int argc, char **argv) {
    cl_platform_id platform;
    cl_device_id device;
    OK(clGetPlatformIDs(1,&platform,NULL));
    OK(clGetDeviceIDs(platform,CL_DEVICE_TYPE_GPU,1,&device,NULL));
    char name[256];
    OK(clGetDeviceInfo(device,CL_DEVICE_NAME,sizeof name,name,NULL));
    printf("GPU %s\n",name);

    cl_int error;
    cl_context ctx=clCreateContext(NULL,1,&device,NULL,NULL,&error);
    OK(error);
    cl_command_queue queue=clCreateCommandQueue(ctx,device,0,&error);
    OK(error);
    char text[2048];
    FILE *f=fopen("kernel.cl","rb");
    CHECK(f);
    size_t bytes=fread(text,1,sizeof text,f);
    CHECK(bytes && feof(f) && !ferror(f) && !fclose(f));
    const char *source=text;
    cl_program program=clCreateProgramWithSource(ctx,1,&source,&bytes,&error);
    OK(error);
#ifdef REQUEST_ARGUMENT_INFO
    const int request=1;
#else
    const int request=argc==2 && !strcmp(argv[1],"--native-info");
#endif
    const char *flag="-cl-kernel-arg-info", *option=request?flag:"";
#ifdef __EMSCRIPTEN__
    CHECK(clBuildProgram(program,1,&device,request?"":flag,NULL,NULL)==CL_INVALID_BUILD_OPTIONS);
    CHECK(clBuildProgram(program,1,&device,"-cl-kernel-arg-info ",NULL,NULL)==CL_INVALID_BUILD_OPTIONS);
#endif
    OK(clBuildProgram(program,1,&device,option,NULL,NULL));
    OK(clGetProgramBuildInfo(program,device,CL_PROGRAM_BUILD_OPTIONS,sizeof name,name,NULL));
    CHECK(!strcmp(name,option));
    size_t count=0;
    OK(clGetProgramInfo(program,CL_PROGRAM_NUM_KERNELS,sizeof count,&count,NULL));
    CHECK(count==2);
    OK(clGetProgramInfo(program,CL_PROGRAM_KERNEL_NAMES,0,NULL,&bytes));
    CHECK(bytes==sizeof "seed;combine");
    OK(clGetProgramInfo(program,CL_PROGRAM_KERNEL_NAMES,bytes,name,NULL));
    CHECK(!strcmp(name,"seed;combine") || !strcmp(name,"combine;seed"));

    cl_uint n=0;
    OK(clCreateKernelsInProgram(program,0,NULL,&n));
    CHECK(n==count);
    cl_kernel seeds[2]={0}, combine[2]={0};
    for (unsigned j=0;j<2;++j) {
        cl_kernel group[2];
        OK(clCreateKernelsInProgram(program,n,group,NULL));
        for (unsigned i=0;i<n;++i) {
            cl_program parent;
            cl_uint args;
            OK(clGetKernelInfo(group[i],CL_KERNEL_PROGRAM,sizeof parent,&parent,NULL));
            OK(clGetKernelInfo(group[i],CL_KERNEL_FUNCTION_NAME,sizeof name,name,NULL));
            OK(clGetKernelInfo(group[i],CL_KERNEL_NUM_ARGS,sizeof args,&args,NULL));
            CHECK(parent==program);
            if (!strcmp(name,"seed") && args==2) seeds[j]=group[i];
            if (!strcmp(name,"combine") && args==3) combine[j]=group[i];
        }
        CHECK(seeds[j] && combine[j]);
    }
    CHECK(seeds[0]!=seeds[1] && combine[0]!=combine[1]);
    OK(clReleaseKernel(combine[1]));
    OK(clReleaseProgram(program));
#ifdef __EMSCRIPTEN__
    CHECK(clGetKernelArgInfo(NULL,0,CL_KERNEL_ARG_NAME,0,NULL,NULL)==CL_INVALID_KERNEL);
    CHECK(clGetKernelArgInfo(combine[1],0,CL_KERNEL_ARG_NAME,0,NULL,NULL)==CL_INVALID_KERNEL);
    CHECK(clGetKernelArgInfo(seeds[0],2,CL_KERNEL_ARG_NAME,0,NULL,NULL)==CL_INVALID_ARG_INDEX);
    CHECK(clGetKernelArgInfo(seeds[0],0,0,0,NULL,NULL)==CL_INVALID_VALUE);
#endif
    CHECK(inspect(seeds[0],0,request)==0);
    CHECK(inspect(combine[0],1,request)==0);
    cl_command_queue reader=clCreateCommandQueue(ctx,device,0,&error);
    OK(error);
    enum { offset=65536, lanes=32 };
    cl_uint alignment;
    OK(clGetDeviceInfo(device,CL_DEVICE_MEM_BASE_ADDR_ALIGN,sizeof alignment,&alignment,NULL));
    CHECK(alignment && (offset*8)%alignment==0);
    static cl_uint results[2*offset/sizeof(cl_uint)];
    for (size_t i=0;i<sizeof results/sizeof *results;++i) results[i]=0xabad1dea;
    cl_uint first[2]={0xfffffff5u,0x4321u};
    cl_mem witness=NULL;
    cl_mem buffers[3];
    for (unsigned i=0;i<3;++i) {
        cl_mem root=clCreateBuffer(ctx,CL_MEM_READ_WRITE|CL_MEM_COPY_HOST_PTR,
                                   sizeof results,results,&error);
        OK(error);
        cl_buffer_region view={offset,lanes*sizeof(cl_uint)};
        buffers[i]=clCreateSubBuffer(root,0,CL_BUFFER_CREATE_TYPE_REGION,&view,&error);
        OK(error);
        if (i==2) {
            // A full read-only sibling, used only after the writer event completes.
            cl_buffer_region full={0,sizeof results};
            witness=clCreateSubBuffer(root,CL_MEM_READ_ONLY,CL_BUFFER_CREATE_TYPE_REGION,&full,&error);
            OK(error);
        }
        OK(clReleaseMemObject(root));
        cl_mem parent=NULL;
        size_t base=0,length=0;
        OK(clGetMemObjectInfo(buffers[i],CL_MEM_ASSOCIATED_MEMOBJECT,sizeof parent,&parent,NULL));
        OK(clGetMemObjectInfo(buffers[i],CL_MEM_OFFSET,sizeof base,&base,NULL));
        OK(clGetMemObjectInfo(buffers[i],CL_MEM_SIZE,sizeof length,&length,NULL));
        CHECK(parent==root && base==offset && length==view.size);
        OK(clSetKernelArg(combine[0],i,sizeof buffers[i],&buffers[i]));
        if (i<2) {
            OK(clSetKernelArg(seeds[i],0,sizeof buffers[i],&buffers[i]));
            OK(clSetKernelArg(seeds[i],1,sizeof first[i],&first[i]));
        }
    }
    OK(clReleaseContext(ctx));
    // Both seed objects are fully bound before either dispatch.
    const size_t global=lanes,local=8;
    for (unsigned i=0;i<2;++i) {
        OK(clEnqueueNDRangeKernel(queue,seeds[i],1,NULL,&global,&local,0,NULL,NULL));
        OK(clReleaseKernel(seeds[i]));
    }
    cl_event written,copied;
    OK(clEnqueueNDRangeKernel(queue,combine[0],1,NULL,&global,&local,0,NULL,&written));
    OK(clReleaseKernel(combine[0]));
    OK(clReleaseMemObject(buffers[0]));
    OK(clReleaseMemObject(buffers[1]));
    OK(clReleaseMemObject(buffers[2]));
    OK(clFlush(queue));
    OK(clEnqueueReadBuffer(reader,witness,CL_FALSE,0,sizeof results,results,1,&written,&copied));
    OK(clReleaseEvent(written));
    OK(clReleaseMemObject(witness));
    OK(clReleaseCommandQueue(queue));
    OK(clFlush(reader));
    OK(clWaitForEvents(1,&copied));
    OK(clReleaseEvent(copied));
    OK(clReleaseCommandQueue(reader));
    for (cl_uint i=0;i<sizeof results/sizeof *results;++i) {
        const cl_uint j=i-offset/sizeof *results;
        CHECK(results[i]==(j<global?((first[0]+j)^(first[1]+j)):0xabad1dea));
    }
    puts("PASS offset kernel to ordered sibling read 131072");
    puts("PASS discover 32");
    return 0;
}
