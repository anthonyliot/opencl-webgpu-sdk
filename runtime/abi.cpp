#include "abi.hpp"
#include <algorithm>
#include <set>
#include <cstring>
#include <string_view>

namespace clwebgpu {
std::optional<std::string> concatenate(unsigned count, const char** strings, const size_t* lengths) {
    if (!count || !strings) return {};
    std::string result;
    for (unsigned i = 0; i < count; ++i) {
        if (!strings[i]) return {};
        const size_t n = lengths && lengths[i] ? lengths[i] : std::char_traits<char>::length(strings[i]);
        if (n > result.max_size() - result.size()) return {};
        result.append(strings[i], n);
    }
    return result;
}

// The stream variant is limited to two float4 arrays and a scalar array.
// Its four float4 and two scalar fields need 72 bytes plus 8 bytes of padding.
static bool streamLayout(const Entry& e) {
    if (e.matrix || e.dimensions != 1 || e.local != Size{64,1,1} ||
        e.maxStreamItems != 128*128*128 || e.args.size() != 9) return false;
    for (unsigned i=0; i<9; ++i) {
        const auto& a = e.args[i];
        const unsigned width = (i<2 || (i>=3 && i<7)) ? 16 : 4;
        if (a.alignment != width) return false;
        if (i<3) {
            if (a.kind != Kind::storage || a.access != Access::read_write) return false;
        } else if (a.kind != Kind::pod_ubo || a.size != width ||
                   a.offset != (i<7 ? (i-3)*16 : 64+(i-7)*4)) return false;
    }
    return true;
}

// The QJulia ray loop has no iteration cap. Only admit the two checked
// orbits and positive epsilon. Color affects shading but never the loop.
bool validRasterArgument(unsigned ordinal, std::span<const std::byte> value) {
    std::array<float,4> a{};
    if (value.size() != (ordinal == 3 ? 4 : 16)) return false;
    std::memcpy(a.data(), value.data(), value.size());
    if (ordinal == 1)
        return a == std::array{-.278f,-.479f,-.231f,.235f} || a == std::array{-.278f,-.479f,0.f,0.f};
    if (ordinal == 3) return a[0] == .003f;
    if (ordinal != 2) return false;
    for (float c : a)
        if (!(c >= -1 && c <= 1)) return false;
    return true;
}

static bool rasterLayout(const Entry& e) {
    const auto size = *e.raster;
    if (size != Size{32,32,1} && size != Size{64,32,1} &&
        size != Size{64,64,1} && size != Size{128,128,1}) return false;
    if (e.matrix || e.maxStreamItems || e.workgroupBytes() || e.dimensions != 2 ||
        e.local != Size{8,32,1} || e.args.size() != 4 ||
        e.builtins != std::vector<std::string>{"global_invocation_id","num_workgroups"}) return false;
    const auto& output = e.args[0];
    if (output.kind != Kind::storage || output.access != Access::write ||
        output.alignment != 4 || output.binding != 0) return false;
    for (unsigned i=1; i<4; ++i) {
        const auto& a = e.args[i];
        const unsigned width = i == 3 ? 4 : 16;
        if (a.kind != Kind::pod_ubo || a.binding != 1 || a.offset != (i-1)*16 ||
            a.size != width || a.alignment != width) return false;
    }
    return true;
}

// Fixed, flat scalar fields. Live POD is a scalar, int3 and scalar.
// Optimized-away arguments still have an ordinal and a value contract.
static std::optional<Layout> fieldLayout(const Entry& e, BindingLimits limits) {
    if (e.name.empty() || e.wgslName.empty() || e.matrix || e.raster || e.maxStreamItems ||
        e.workgroupBytes() || e.dimensions != 1 || e.local != Size{1,1,1} ||
        e.builtins != std::vector<std::string>{"global_invocation_id"} ||
        e.fixedElements > UINT32_MAX / sizeof(float)) return {};
    unsigned buffers = 0, host = 0, ordinal = 0;
    std::optional<unsigned> uniform;
    std::vector<PodField> fields;
    for (const auto& a : e.args) {
        if (a.ordinal != ordinal++ || a.group) return {};
        if (a.kind == Kind::storage) {
            if (a.binding != buffers++ || a.binding >= limits.bindings || a.offset || a.size ||
                a.alignment != 4 || !a.fixedWords.empty() || a.access == Access::uniform) return {};
            continue;
        }
        const bool vector = a.fixedWords.size() == 3;
        if ((!vector && a.fixedWords.size() != 1) || a.access != Access::uniform ||
            a.size != (vector ? 16 : 4) || a.alignment != a.size) return {};
        if (vector) {
            uint32_t product = 1;
            for (auto extent : a.fixedWords) {
                if (!extent || extent > e.fixedElements / product) return {};
                product *= extent;
            }
            if (product != e.fixedElements) return {};
        }
        if (a.kind == Kind::host_only) {
            if (a.binding != UINT32_MAX || a.offset || vector != (host == 0)) return {};
            ++host;
        } else {
            if (a.kind != Kind::pod_ubo || a.binding >= limits.bindings ||
                (uniform && *uniform != a.binding) || a.offset != fields.size()*16 ||
                vector != (fields.size() == 1)) return {};
            uniform = a.binding;
            fields.push_back({a.offset, vector ? 12u : 4u, a.alignment});
        }
    }
    if (!buffers || buffers > limits.storage || (host && host != 2)) return {};
    if (uniform && (host || fields.size() != 3 || *uniform != buffers ||
                    !limits.uniforms || limits.maxUniformBytes < 48)) return {};
    auto block = PodBlock::create(uniform ? 48 : 0, std::move(fields));
    if (!block) return {};
    return Layout{uniform.value_or(0), std::move(*block)};
}

std::optional<uint64_t> requiredBytes(Capacity expr, Size global, unsigned stride) {
    // Address math must fit both the shader's index domain and wasm32.
    if (expr == Capacity::packed_triples) {
        if (stride != 4) return {};
        stride = 12; // checked lane * 3 + {0,1,2}, in scalar words
    } else if (expr != Capacity::full_dispatch_u32 || (stride != 4 && stride != 8 && stride != 16)) return {};
    if (!global[0] || global[0] > UINT32_MAX / stride ||
        global[1] != 1 || global[2] != 1) return {};
    return global[0] * stride;
}

static std::optional<Layout> bufferLayout(const Entry& e, BindingLimits limits) {
    const auto& rule = *e.automatic;
    if (e.dimensions != 1 || e.matrix || e.raster || e.maxStreamItems || e.fixedElements ||
        e.workgroupBytes() || e.builtins != std::vector<std::string>{"global_invocation_id"} ||
        e.args.empty() || e.args.size() > 24 || e.name.empty() ||
        (e.name != e.wgslName && (e.name.back() < '0' || e.name.back() > '9' || e.wgslName != e.name + "_")) ||
        e.name.find('\0') != std::string::npos) return {};
    if (rule.capacity == Capacity::packed_triples) {
        if (rule.recordSlots || !rule.outputs.empty() || !rule.recordBytes ||
            rule.recordBytes > 65536 || rule.recordBytes % 4 || !rule.requiredLocalX ||
            rule.types.size() != e.args.size() || e.args.size() < 2) return {};
        unsigned configs = 0, streams = 0;
        for (size_t i = 0; i < e.args.size(); ++i) {
            const auto& a = e.args[i];
            if (rule.types[i] != Element::f32 && rule.types[i] != Element::u32) return {};
            if (a.kind != Kind::storage) continue;
            if (a.access == Access::read) ++configs;
            else if (a.access == Access::read_write && rule.types[i] == Element::f32) ++streams;
            else return {};
        }
        if (configs != 1 || streams != 1) return {};
    } else if (rule.capacity != Capacity::full_dispatch_u32 || rule.recordBytes) return {};
    if (rule.recordSlots && (rule.recordSlots > 4096 || rule.types.empty() ||
        (rule.types.front() != Element::f32x4 && rule.types.front() != Element::u32x4) || e.args.front().kind != Kind::storage ||
        e.args.front().access != Access::read || !rule.outputs.empty())) return {};
    if (!rule.types.empty() && (rule.types.size() != e.args.size() ||
        std::none_of(rule.types.begin(), rule.types.end(), [](Element t){ return t != Element::u32; })))
        return {};
    unsigned ordinal = 0, storage = 0, writes = 0;
    std::optional<unsigned> uniform;
    std::vector<PodField> fields;
    size_t cursor = 0;
    for (const auto& arg : e.args) {
        unsigned width;
        switch (rule.types.empty() ? Element::u32 : rule.types[ordinal]) {
        case Element::u32: case Element::f32: width = 4; break;
        case Element::f32x2: width = 8; break;
        case Element::u32x4: if (!rule.recordSlots || ordinal) return {}; [[fallthrough]];
        case Element::f32x4: width = 16; break;
        default: return {};
        }
        if (arg.ordinal != ordinal++ || arg.group || arg.binding >= limits.bindings ||
            arg.alignment != width || !arg.fixedWords.empty()) return {};
        if (arg.kind == Kind::storage) {
            if (arg.binding != storage++ || arg.offset || arg.size ||
                (arg.access != Access::read && arg.access != Access::write && arg.access != Access::read_write))
                return {};
            if (!rule.outputs.empty() && (rule.types.empty() || rule.types[arg.ordinal] != Element::f32x4))
                return {};
            if (arg.access != Access::read) {
                if (!rule.outputs.empty() && (writes >= rule.outputs.size() || rule.outputs[writes] != arg.ordinal))
                    return {};
                ++writes;
            }
        } else if (arg.kind == Kind::pod_ubo) {
            cursor = (cursor + width - 1) / width * width;
            if (arg.size != width || arg.access != Access::uniform || arg.offset != cursor ||
                (uniform && *uniform != arg.binding)) return {};
            uniform = arg.binding;
            fields.push_back({cursor, width, width});
            cursor += width;
        } else return {};
    }
    if ((rule.outputs.empty() ? writes != 1 : (writes < 2 || writes != rule.outputs.size())) || storage > 8 || storage > limits.storage || fields.size() > 16 ||
        (uniform && (*uniform != storage || !limits.uniforms)) ||
        rule.uniformBytes != ((cursor+15)/16)*16 || rule.uniformBytes > limits.maxUniformBytes)
        return {};
    auto block = PodBlock::create(rule.uniformBytes, std::move(fields));
    if (!block) return {};
    return Layout{uniform.value_or(0), std::move(*block)};
}

std::optional<Layout> layout(const Entry& entry, BindingLimits limits) {
    if (entry.automatic) return bufferLayout(entry, limits);
    if (entry.fixedElements) return fieldLayout(entry, limits);
    const bool stream = entry.maxStreamItems != 0;
    const bool vectors = stream || entry.raster;
    const size_t uniformBytes = entry.raster ? 48 : stream ? 80 : 16;
    if (entry.raster) {
        if (!rasterLayout(entry)) return {};
    } else if (stream) {
        if (!streamLayout(entry)) return {};
    } else if (entry.matrix) {
        const auto& m = *entry.matrix;
        const std::set<unsigned> roles{m.rows, m.columns, m.inner, m.left, m.right, m.output};
        if (entry.dimensions != 2 || entry.local != Size{16, 16, 1} || entry.args.size() != 6 ||
            roles.size() != 6 || *roles.rbegin() >= entry.args.size())
            return {};
        for (unsigned i : {m.rows, m.columns, m.inner})
            if (entry.args[i].kind != Kind::pod_ubo) return {};
        for (unsigned i : {m.left, m.right, m.output})
            if (entry.args[i].kind != Kind::storage ||
                entry.args[i].access != (i == m.output ? Access::write : Access::read)) return {};
    } else if (entry.dimensions != 1 || entry.local != Size{1, 1, 1}) {
        return {};
    }
    if (entry.name.empty() || entry.wgslName.empty() || !limits.uniforms || limits.maxUniformBytes < uniformBytes ||
        entry.workgroupBytes() > limits.maxWorkgroupBytes) return {};
    if (entry.matrix && entry.matrix->tiled) {
        if (entry.builtins != std::vector<std::string>{"local_invocation_id", "workgroup_id"} ||
            entry.tileBytes != std::array<uint32_t, 2>{1024, 1024}) return {};
    } else if (!entry.raster && (entry.workgroupBytes() || entry.builtins != std::vector<std::string>{"global_invocation_id"})) {
        return {};
    }
    std::set<unsigned> storage;
    std::optional<unsigned> uniform;
    std::vector<PodField> fields;
    for (const auto& a : entry.args) {
        if (!a.fixedWords.empty() || a.group || a.ordinal != storage.size() + fields.size() || a.binding >= limits.bindings ||
            (!vectors && a.alignment != 4))
            return {};
        switch (a.kind) {
        case Kind::storage:
            if (a.offset || a.size || (!stream && a.access != Access::read && a.access != Access::write) ||
                !storage.insert(a.binding).second)
                return {};
            break;
        case Kind::pod_ubo:
            if (a.access != Access::uniform || (!vectors && a.size != 4) || (uniform && *uniform != a.binding)) return {};
            uniform = a.binding;
            fields.push_back({a.offset, a.size, a.alignment});
            break;
        default:
            return {};
        }
    }
    if (!uniform || storage.contains(*uniform) || storage.empty() || storage.size() > limits.storage)
        return {};
    auto block = PodBlock::create(uniformBytes, std::move(fields));
    if (!block) return {};
    return Layout{*uniform, std::move(*block)};
}

std::optional<std::vector<size_t>> requiredElements(const Entry& entry, Size global,
                                                    std::span<const std::byte> pod) {
    std::vector<size_t> counts(entry.args.size());
    if (entry.raster) {
        if (global != *entry.raster || pod.size() != 48 || !rasterLayout(entry)) return {};
        counts[0] = global[0] * global[1]; // At most 16,384 packed u32 pixels.
        return counts;
    }
    if (!entry.matrix) {
        if (entry.fixedElements && global != Size{entry.fixedElements,1,1}) return {};
        if (entry.maxStreamItems && (global[0] > entry.maxStreamItems || pod.size()!=80)) return {};
        if (global[0] > SIZE_MAX / sizeof(float)) return {};
        for (auto& a : entry.args)
            if (a.kind == Kind::storage) {
                // The admitted storage types have stride equal to alignment.
                const size_t stride = entry.maxStreamItems ? a.alignment : sizeof(float);
                if (!stride || global[0] > SIZE_MAX / stride) return {};
                counts[a.ordinal] = global[0] * stride / sizeof(float);
            }
        return counts;
    }
    if (pod.size() != 16) return {};
    const auto& m = *entry.matrix;
    auto get = [&](unsigned i) {
        int32_t value;
        std::memcpy(&value, pod.data() + entry.args[i].offset, sizeof(value));
        return value;
    };
    const int32_t rows = get(m.rows), cols = get(m.columns), inner = get(m.inner);
    if (rows <= 0 || cols <= 0 || inner <= 0 || inner > 4096 ||
        uint64_t(rows) != global[0] || uint64_t(cols) != global[1]) return {};
    // Widen before multiplying. The original kernel indexes with signed int.
    auto assign = [&](unsigned i, uint64_t count) {
        if (count > INT32_MAX || count > SIZE_MAX / sizeof(float)) return false;
        counts[i] = count;
        return true;
    };
    // Address the last live element, including any gap between rows. A
    // partial K tile would be silently skipped by the original tiled loop.
    if (m.tiled && (inner % 16 || rows < inner || inner < cols)) return {};
    const uint64_t strideA = m.tiled ? rows : inner;
    const uint64_t strideB = m.tiled ? inner : cols;
    if (!assign(m.left, (rows - 1) * strideA + inner) ||
        !assign(m.right, (inner - 1) * strideB + cols) ||
        !assign(m.output, uint64_t(rows) * cols)) return {};
    return counts;
}

// The installed registry is generated after source/reflection reconciliation.
// Check completeness, meaningful source spans and consistency with the ABI.
// Do not try to parse untrusted OpenCL source at runtime.
static bool argumentMetadata(const Package& p, const Entry& e) {
    const auto& contract=*e.automatic;
    const auto& info=contract.argumentInfo;
    if (p.options.empty()) return info.empty();
    if (info.size()!=e.args.size() || contract.recordBytes || contract.recordSlots ||
        contract.capacity!=Capacity::full_dispatch_u32 ||
        (!contract.types.empty() && contract.types.size()!=info.size())) return false;
    auto identifier=[](char c) {
        return c=='_' || (c>='a' && c<='z') || (c>='A' && c<='Z') || (c>='0' && c<='9');
    };
    std::set<std::string_view> names;
    size_t end=0;
    for (size_t i=0; i<info.size(); ++i) {
        const auto& [name,type,offset,isConst]=info[i];
        const auto& a=e.args[i];
        if (name.empty() || (name[0]>='0' && name[0]<='9') ||
            !std::all_of(name.begin(),name.end(),identifier) || !names.insert(name).second ||
            offset<end || offset>p.source.size() || name.size()>p.source.size()-offset ||
            p.source.compare(offset,name.size(),name)!=0 ||
            (offset && identifier(p.source[offset-1]))) return false;
        end=offset+name.size();
        if (end<p.source.size() && identifier(p.source[end])) return false;
        if (isConst && (a.kind!=Kind::storage || a.access!=Access::read)) return false;
        std::string expected;
        switch (contract.types.empty()?Element::u32:contract.types[i]) {
        case Element::u32: expected="uint"; break;
        case Element::f32: expected="float"; break;
        case Element::f32x2: expected="float2"; break;
        case Element::f32x4: expected="float4"; break;
        default: return false;
        }
        if (a.kind==Kind::storage) expected+='*';
        if (expected!=type) return false;
    }
    return true;
}

bool supported(const Package& p, BindingLimits limits) {
    if (p.version == 2) {
        const bool relaxed = p.features == std::vector<std::string>{"relaxed-fp32-v1"};
        if (p.schemaVersion != 1 || p.policy != "buffers-v1" || p.compiler.empty() ||
            (!p.options.empty() && p.options!="-cl-kernel-arg-info") || !p.wgsl.empty() || (!relaxed && !p.features.empty()) ||
            p.source.empty() || p.source.size() > 65536 || p.source.find('\0') != std::string::npos ||
            p.entries.empty() || p.entries.size() > 16 || p.variants.empty() || p.variants.size() > 8)
            return false;
        uint64_t previous = 0;
        for (const auto& v : p.variants) {
            if (v.local[0] <= previous || v.local[0] > 256 || v.local[1] != 1 || v.local[2] != 1 ||
                v.wgsl.empty() || v.wgsl.find('\0') != std::string::npos) return false;
            previous = v.local[0];
        }
        std::set<std::string> names;
        const auto& first = p.entries.front().automatic;
        for (const auto& e : p.entries) {
            if (!e.automatic || relaxed == e.automatic->types.empty() || (e.name != e.wgslName && p.entries.size() != 1) ||
                !names.insert(e.name).second || !layout(e, limits) || !argumentMetadata(p,e) ||
                e.local != p.variants.back().local || e.automatic->requiredLocalX != first->requiredLocalX ||
                (first->requiredLocalX && (first->requiredLocalX != previous || p.variants.size() != 1)))
                return false;
        }
        return true;
    }
    if (!p.variants.empty() || !p.policy.empty() || p.schemaVersion) return false;
    if (p.version != 1 || p.compiler.empty() || !p.features.empty() || p.entries.empty() ||
        p.source.empty() || p.wgsl.empty())
        return false;
    std::set<std::string> names, symbols;
    for (const auto& e : p.entries)
        if (e.automatic || !layout(e, limits) || !names.insert(e.name).second || !symbols.insert(e.wgslName).second)
            return false;
    return true;
}
} // namespace clwebgpu
