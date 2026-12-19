#include <CL/opencl.hpp>
#include <array>
#include <fstream>
#include <iostream>
#include <iterator>
#define CHECK(x) do { if (!(x)) { std::cerr << "failure on line " << __LINE__ << '\n'; return 1; } } while (0)

int main(int argc, char **argv) {
    std::vector<cl::Platform> platforms;
    CHECK(!cl::Platform::get(&platforms) && !platforms.empty());
    std::vector<cl::Device> devices;
    CHECK(!platforms.front().getDevices(CL_DEVICE_TYPE_GPU, &devices) && !devices.empty());
    const auto& device = devices.front();
    cl_int err;
    std::cout << "GPU " << device.getInfo<CL_DEVICE_NAME>(&err) << '\n';
    CHECK(!err);
    cl::Context context(device, nullptr, nullptr, nullptr, &err);
    CHECK(!err);
    cl::CommandQueue queue(context, device, 0, &err);
    CHECK(!err);
    auto parent = queue.getInfo<CL_QUEUE_CONTEXT>(&err);
    CHECK(!err && parent() == context());

    std::ifstream file("kernel.cl", std::ios::binary);
    CHECK(file);
    std::string source(std::istreambuf_iterator<char>(file), {});
    cl::Program program(context, source, false, &err);
    CHECK(!err && !program.build({device}, ""));
    cl::Kernel kernel(program, "gain", &err);
    CHECK(!err);
    CHECK(kernel.getInfo<CL_KERNEL_NUM_ARGS>(&err) == 3 && !err);
    CHECK(kernel.getInfo<CL_KERNEL_FUNCTION_NAME>(&err) == "gain" && !err);
    CHECK(kernel.getInfo<CL_KERNEL_PROGRAM>(&err)() == program() && !err);
    std::array<float, 128> input{}, output{};
    for (int i=0; i<128; ++i) input[i] = (i-64)*0.25f;
    cl::Buffer src(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof input, input.data(), &err);
    CHECK(!err);
    cl::Buffer dst(context, CL_MEM_WRITE_ONLY, sizeof output, nullptr, &err);
    CHECK(!err);
    CHECK(dst.getInfo<CL_MEM_SIZE>(&err) == sizeof output && !err);
    CHECK(!kernel.setArg(0, src) && !kernel.setArg(1, dst));
    for (float factor : {2.f, -0.5f}) {
        CHECK(!kernel.setArg(2, factor));
        CHECK(!queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(128), cl::NDRange(16)));
        CHECK(!kernel.setArg(2, 0.f));
        CHECK(!queue.enqueueReadBuffer(dst, CL_TRUE, 0, sizeof output, output.data()));
        for (int i=0; i<128; ++i) CHECK(output[i] == input[i]*factor);
    }
    CHECK(!queue.finish());
    std::cout << "PASS gain 256\n";
    return 0;
}
