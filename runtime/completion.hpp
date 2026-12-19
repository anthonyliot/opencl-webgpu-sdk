#pragma once
#include "planning.hpp"
#include <cstring>
#include <utility>

namespace clwebgpu::gpu {
// The callback owns this state, never the destination. A rejected or late map
// still needs unmapping, but it has no authority to write to the caller.
struct Completion {
    EventState state = EventState::queued;
    void* destination = nullptr;
    size_t bytes = 0;
    bool mapped = false;
    std::optional<Rect> scatter;

    template<class Unmap> void cancel(Unmap unmap) {
        if (state == EventState::complete) return;
        state = EventState::failed;
        destination = nullptr;
        if (std::exchange(mapped, false)) unmap();
    }
    template<class Unmap> bool mapReady(Unmap unmap) {
        if (state == EventState::failed || !destination) {
            unmap();
            return false;
        }
        mapped = true;
        return true;
    }
    template<class Unmap> bool copy(const void* data, Unmap unmap) {
        if (!data || !mapped || !destination || state == EventState::failed) return false;
        auto* dst = static_cast<std::byte*>(std::exchange(destination, nullptr));
        if (scatter) {
            for (size_t i=0;i<scatter->rows;++i)
                std::memcpy(dst+scatter->at(i),static_cast<const std::byte*>(data)+i*scatter->width,scatter->width);
        } else std::memcpy(dst, data, bytes);
        mapped = false;
        unmap();
        return true;
    }
};

constexpr bool deliberateLoss(bool shutdownRequested, bool destroyedReason) {
    return shutdownRequested && destroyedReason;
}
}
