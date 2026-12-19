#pragma once
#include <CL/cl.h>
#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace clwebgpu {
// Internal evidence of an acknowledged whole-buffer transfer. This does not
// certify the structure of the bytes or grant permission to dispatch a kernel.
class Upload {
    template<class, size_t> friend class UploadGroup;
    using Bytes = std::vector<std::byte>;
    std::shared_ptr<const Bytes> image;
    explicit Upload(std::span<const std::byte> src)
        : image(std::make_shared<const Bytes>(src.begin(), src.end())) {}
    bool write(cl_command_queue, cl_mem) const;
public:
    static std::optional<Upload> replace(cl_command_queue, cl_mem, std::span<const std::byte>);
    bool current(cl_mem) const;
    std::span<const std::byte> bytes() const { return image ? std::span(*image) : std::span<const std::byte>{}; }
};

// One private owner per logical group. Schema is a value with equality and
// a read-only validate() method. Only the host observation is transactional.
// A device error can leave partial writes, but never a current group token.
template<class Schema, size_t N> class UploadGroup {
    static_assert(N > 0);
public:
    using Targets = std::array<cl_mem, N>;
    using Sources = std::array<std::span<const std::byte>, N>;
    struct Snapshot {
        Schema shape;
        Targets buffers;
        std::vector<Upload> images;
    };
    using Token = std::shared_ptr<const Snapshot>;

    UploadGroup() = default;
    UploadGroup(const UploadGroup&) = delete;
    UploadGroup& operator=(const UploadGroup&) = delete;

    bool current(const Token& token, const Targets& targets, const Schema& shape) const {
        if (!token || token != latest || token->buffers != targets || !(token->shape == shape)) return false;
        for (size_t i = 0; i < N; ++i)
            if (!token->images[i].current(targets[i])) return false;
        return true;
    }

    Token replace(cl_command_queue queue, Targets targets, const Sources& sources, Schema shape) {
        if (replacing) return {};
        replacing = true;
        struct Reset { bool& flag; ~Reset() { flag = false; } } reset{replacing};
        latest.reset();
        cl_context context{};
        if (clGetCommandQueueInfo(queue, CL_QUEUE_CONTEXT, sizeof context, &context, nullptr)) return {};
        Snapshot next{shape, targets, {}};
        next.images.reserve(N);
        Sources copies;
        // Capture ALL inputs before a blocking write can suspend Wasm.
        for (size_t i = 0; i < N; ++i) {
            cl_context parent{};
            size_t size{};
            if (clGetMemObjectInfo(targets[i], CL_MEM_CONTEXT, sizeof parent, &parent, nullptr) ||
                parent != context || clGetMemObjectInfo(targets[i], CL_MEM_SIZE, sizeof size, &size, nullptr) ||
                size != sources[i].size()) return {};
            for (size_t j = 0; j < i; ++j) {
                auto a = reinterpret_cast<uintptr_t>(sources[i].data());
                auto b = reinterpret_cast<uintptr_t>(sources[j].data());
                if (targets[i] == targets[j] ||
                    (a < b ? b-a < size : a-b < sources[j].size())) return {};
            }
            next.images.push_back(Upload(sources[i]));
            copies[i] = next.images.back().bytes();
        }
        if (!next.shape.validate(copies)) return {};
        for (size_t i = 0; i < N; ++i)
            if (!next.images[i].write(queue, targets[i])) return {};
        for (size_t i = 0; i < N; ++i)
            if (!next.images[i].current(targets[i])) return {};
        latest = std::make_shared<const Snapshot>(std::move(next));
        return latest;
    }
private:
    Token latest;
    bool replacing = false;
};
} // namespace clwebgpu
