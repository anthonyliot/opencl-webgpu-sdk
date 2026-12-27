#pragma once
#include <cassert>
#include <cstddef>
#include <utility>

namespace clwebgpu::gpu {
// One device, one idle CopyDst | MapRead buffer. Never index by logical
// storage, queue, application, or event. Only acquire in the owning module.
// Other submitted commands own their own staging. No waits or capacity growth.
template<class Handle, size_t Cap>
class ReadSlot {
    Handle idle{};
    size_t capacity = 0;
public:
    ReadSlot() = default;
    ReadSlot(const ReadSlot&) = delete;
    ReadSlot& operator=(const ReadSlot&) = delete;
    void close() {
        capacity = 0;
        auto old = std::exchange(idle, Handle{});
        if (old) old.Destroy();
    }
    template<class Create>
    Handle take(size_t bytes, Create create) {
        if (idle && bytes == capacity) {
            capacity = 0;
            return std::exchange(idle, Handle{});
        }
        close();
        return create(bytes);
    }
    // The caller has validated the complete command, copied its exact payload
    // and successfully unmapped. Do not call on failed or cancelled commands.
    void retired(size_t bytes, Handle h) {
        assert(h && bytes);
        if (bytes > Cap || idle) {
            h.Destroy();
        } else {
            idle = std::move(h);
            capacity = bytes;
        }
    }
};
}
