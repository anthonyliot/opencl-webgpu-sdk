#include <CL/opencl.hpp>

// Verify that native and WebAssembly C++ hosts see the same information as
// their own C API. The native platform can expose a different extension set.
extern "C" int match_bindings(cl_platform_id p, cl_device_id d, const char* platformNames,
                              const char* deviceNames, const char* builtins) {
    cl::Platform platform(p);
    cl::Device device(d, true);
    cl_int error;
    if (platform.getInfo<CL_PLATFORM_EXTENSIONS>(&error) != platformNames || error) return 0;
    if (device.getInfo<CL_DEVICE_EXTENSIONS>(&error) != deviceNames || error) return 0;
    if (device.getInfo<CL_DEVICE_BUILT_IN_KERNELS>(&error) != builtins || error) return 0;
    return device.getInfo<CL_DEVICE_REFERENCE_COUNT>(&error) == 1 && !error;
}
