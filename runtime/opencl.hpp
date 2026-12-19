#pragma once
#include "core.hpp"
namespace clwebgpu {
// Embedder lifecycle, separate from the OpenCL C ABI.
bool install(Package);
bool shutdown();
} // namespace clwebgpu
