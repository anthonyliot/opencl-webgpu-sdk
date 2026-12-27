// Khronos C++ bindings, with raw public calls only for refusal sentinels.
#include <CL/opencl.hpp>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(e) do { if (!(e)) { std::fprintf(stderr,"hinge %d %s\n",__LINE__,#e); std::exit(2); } } while (0)
#define OK(x) CHECK((x)==CL_SUCCESS)
using Words=std::array<cl_uint,256>;
using Wait=std::vector<cl::Event>;
#if defined(__EMSCRIPTEN__) || defined(JOINT_PRIVATE)
struct Notice {
    unsigned count=0;
    cl_int status=777;
    static void CL_CALLBACK receive(cl_event, cl_int status, void *data) {
        auto &n=*static_cast<Notice*>(data);
        n.count++;
        n.status=status;
    }
};

static void adversarial(const cl::Device& device,const cl::Context& ctx,
                        const cl::CommandQueue& cpu,const cl::CommandQueue& peer,
                        const cl::Buffer& root,const cl::Buffer& view,const Words& base) {
    constexpr auto failed=CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST;
    cl_int err;
    cl::Context other(device,nullptr,nullptr,nullptr,&err); OK(err);
    cl::UserEvent remote(other,&err); OK(err);
    cl::UserEvent dead(ctx,&err); OK(err);
    OK(dead.setStatus(-77));
    auto guard=remote();
    auto count=[&] {
        cl_uint n=view.getInfo<CL_MEM_MAP_COUNT>(&err); OK(err);
        return n;
    };
    auto negative=[&](cl_bool block,cl_event dependency,cl_int code) {
        CHECK(!clEnqueueMapBuffer(cpu(),view(),block,CL_MAP_WRITE,8,64,1,&dependency,&guard,&err));
        CHECK(err==code && guard==remote() && count()==0);
    };
    for (auto block:{CL_TRUE,CL_FALSE}) {
        negative(block,remote(),CL_INVALID_CONTEXT);
        negative(block,dead(),failed);
    }
    OK(remote.setStatus(CL_COMPLETE));
    for (bool dropUnmap:{false,true}) {
        cl::UserEvent gate(ctx,&err); OK(err);
        negative(CL_TRUE,gate(),CL_INVALID_OPERATION);
        Wait waits{gate};
        cl::Event delayed;
        if (dropUnmap) {
            auto *p=static_cast<cl_uint*>(cpu.enqueueMapBuffer(view,CL_TRUE,CL_MAP_WRITE,8,64,nullptr,nullptr,&err));
            CHECK(!err && p && count()==1);
            for (unsigned j=0;j<16;++j) p[j]=~base[j+66];
            auto previous=dead();
            CHECK(clEnqueueUnmapMemObject(cpu(),view(),p,1,&previous,&guard)==failed);
            auto stranger=remote();
            CHECK(clEnqueueUnmapMemObject(peer(),view(),p,1,&stranger,&guard)==CL_INVALID_CONTEXT);
            CHECK(guard==remote() && count()==1);
            OK(cpu.enqueueUnmapMemObject(view,p,&waits,&delayed));
            CHECK(count()==0);
        } else {
            CHECK(cpu.enqueueMapBuffer(view,CL_FALSE,CL_MAP_READ|CL_MAP_WRITE,8,64,&waits,&delayed,&err));
            CHECK(!err && count()==1);
        }
        waits.clear();
        Notice n;
        OK(delayed.setCallback(CL_COMPLETE,Notice::receive,&n));
        OK(cpu.flush());
        CHECK(!n.count && delayed.wait()==CL_INVALID_OPERATION);
        OK(gate.setStatus(-23));
        CHECK(delayed.wait()==failed);
        CHECK(n.count==1 && n.status==failed && count()==0);
        CHECK(delayed.getInfo<CL_EVENT_COMMAND_EXECUTION_STATUS>(&err)==failed && !err);
        CHECK(cpu.finish()==CL_OUT_OF_RESOURCES);
        OK(cpu.finish());
        // A discarded map must neither publish edits nor block later ownership.
        auto *retry=static_cast<cl_uint*>(peer.enqueueMapBuffer(root,CL_TRUE,CL_MAP_READ|CL_MAP_WRITE,264,64,
                                                                nullptr,nullptr,&err));
        CHECK(!err && retry);
        for (unsigned j=0;j<16;++j) CHECK(retry[j]==base[66+j]);
        OK(peer.enqueueUnmapMemObject(root,retry));
        OK(peer.finish());
        Words observed{};
        OK(cpu.enqueueReadBuffer(root,CL_TRUE,0,sizeof observed,observed.data()));
        CHECK(observed==base && n.count==1);
    }
}
#endif

int main(int argc,char **argv) {
    (void)argc; (void)argv;
    cl_int err;
    std::vector<cl::Platform> platforms;
    OK(cl::Platform::get(&platforms)); CHECK(!platforms.empty());
    std::vector<cl::Device> devices;
    OK(platforms[0].getDevices(CL_DEVICE_TYPE_GPU,&devices)); CHECK(!devices.empty());
    const auto& dev=devices.front();
    cl::Context ctx(dev,nullptr,nullptr,nullptr,&err); OK(err);
    cl::CommandQueue a(ctx,dev,0,&err); OK(err);
    cl::CommandQueue b(ctx,dev,0,&err); OK(err);
    Words base{};
    for (size_t j=0;j<base.size();++j) base[j]=cl_uint(j*731u)^0xc03300d5u;
    cl::Buffer root(ctx,CL_MEM_COPY_HOST_PTR|CL_MEM_READ_WRITE,sizeof base,base.data(),&err); OK(err);
    cl_buffer_region region{256,256};
    cl::Buffer view=root.createSubBuffer(0,CL_BUFFER_CREATE_TYPE_REGION,&region,&err); OK(err);
    unsigned vetoes=0;
#if defined(__EMSCRIPTEN__) || defined(JOINT_PRIVATE)
    adversarial(dev,ctx,a,b,root,view,base);
    vetoes=2;
#endif
    cl_uint hash=2166136261u;
    for (unsigned turn=0;turn<4;++turn) {
        cl::UserEvent left(ctx,&err); OK(err);
        cl::UserEvent right(ctx,&err); OK(err);
        cl::Event x,y;
        Wait waits{left,right};
        auto *p=static_cast<const cl_uint*>(a.enqueueMapBuffer(root,CL_FALSE,CL_MAP_READ,256,256,&waits,&x,&err));
        CHECK(!err && p);
        auto *q=static_cast<const cl_uint*>(b.enqueueMapBuffer(view,CL_FALSE,CL_MAP_READ,0,256,&waits,&y,&err));
        CHECK(!err && q);
        waits.clear();
        OK((turn%2 ? left:right).setStatus(CL_COMPLETE));
        OK((turn%2 ? right:left).setStatus(CL_COMPLETE));
        OK(a.flush()); OK(b.flush());
        OK(y.wait()); OK(x.wait());
        for (unsigned i=0;i<64;++i) {
            CHECK(p[i]==base[64+i] && q[i]==p[i]);
            hash=(hash^q[i])*16777619u;
        }
        cl::Event done;
        OK(b.enqueueUnmapMemObject(view,const_cast<cl_uint*>(q),nullptr,&done));
        OK(b.flush());
        Wait after{done};
        OK(a.enqueueUnmapMemObject(root,const_cast<cl_uint*>(p),&after));
        OK(a.finish()); OK(b.finish());
    }
    std::printf("hinge PASS words=512 hash=%08x discarded=%u\n",hash,vetoes);
    return 0;
}
