#pragma once
#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>
#include "planning.hpp"

namespace clwebgpu {
using Size = std::array<uint64_t, 3>;
enum class Kind { storage, pod_ubo, host_only };
enum class Access { read, write, uniform, read_write };
struct Argument {
    unsigned ordinal, group, binding;
    Kind kind;
    Access access;
    size_t offset, size, alignment;
    // Exact meaningful words of fixed host POD. An int3 has no fourth value.
    std::vector<uint32_t> fixedWords{};
};
// Ordinals come from reflection. The bounds contract belongs to the
// audited entry, never to a kernel name supplied by the caller.
struct MatrixLayout {
    unsigned rows, columns, inner, left, right, output;
    // The tiled variant indexes A and B with M and K as row strides.
    bool tiled = false;
};
// Empty type table is the original A0 all-u32 contract. A1 supplies one
// element type per ordinal. The size expression never uses a POD count.
enum class Element { u32, f32, f32x2, f32x4, u32x4 };
enum class Capacity { full_dispatch_u32, packed_triples };
// Verified source tokens, distinct from the optimized storage access mode.
struct ParameterInfo {
    std::string name, typeName;
    size_t sourceOffset;
    bool pointeeConst;
};
struct BufferContract {
    unsigned uniformBytes;
    unsigned requiredLocalX; // 0 when specialization is selectable
    Capacity capacity;
    std::vector<Element> types = {};
    std::vector<unsigned> outputs = {}; // explicit ordinals for disjoint vector stores
    // Optional single immutable record at binding zero, in physical vec4 slots.
    unsigned recordSlots = 0;
    // Scalar-addressed immutable record paired with a packed f32 triple stream.
    unsigned recordBytes = 0;
    // Empty string means inspected and absent. No value means unavailable.
    std::optional<std::string> attributes = {};
    std::vector<ParameterInfo> argumentInfo = {};
};
struct ShaderVariant {
    Size local;
    std::string wgsl;
};
struct Entry {
    std::string name, wgslName;
    Size local;
    std::vector<Argument> args;
    std::vector<std::string> builtins;
    unsigned dimensions = 1;
    std::optional<MatrixLayout> matrix = {};
    std::array<uint32_t, 2> tileBytes{};
    // Profile-specific vector stream. Zero retains the original scalar ABI.
    uint32_t maxStreamItems = 0;
    // Fixed pixel grid encoded by the host source prefix, never a GL image.
    std::optional<Size> raster = {};
    uint32_t fixedElements = 0;
    std::optional<BufferContract> automatic = {};
    uint64_t workgroupBytes() const { return uint64_t(tileBytes[0]) + tileBytes[1]; }
};
struct Package {
    std::string source, options, wgsl;
    unsigned version = 0;
    std::string compiler;
    std::vector<std::string> features;
    std::vector<Entry> entries;
    std::vector<ShaderVariant> variants = {};
    std::string policy = {};
    unsigned schemaVersion = 0;
};
struct Layout {
    unsigned binding;
    PodBlock block;
};
struct BindingLimits {
    unsigned bindings, storage, uniforms;
    uint64_t maxUniformBytes;
    uint64_t maxWorkgroupBytes = 0;
};
std::optional<Layout> layout(const Entry&, BindingLimits);
// For a validated layout and complete POD snapshot, indexed by argument ordinal.
std::optional<std::vector<size_t>> requiredElements(const Entry&, Size, std::span<const std::byte>);
std::optional<uint64_t> requiredBytes(Capacity, Size, unsigned stride = 4);
bool validRasterArgument(unsigned ordinal, std::span<const std::byte> value);
bool supported(const Package&, BindingLimits);
std::optional<std::string> concatenate(unsigned count, const char** strings, const size_t* lengths);
} // namespace clwebgpu
