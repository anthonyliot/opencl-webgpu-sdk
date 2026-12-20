#pragma once
#include "core.hpp"
#include <memory>
#include <span>

namespace clwebgpu::gpu {
struct Buffer;
struct Pipeline;
struct Command;
using Storage = std::shared_ptr<Buffer>;
using Executable = std::shared_ptr<Pipeline>;
using Ticket = std::shared_ptr<Command>;
inline constexpr size_t bindingAlignment = 256;
struct Binding {
    unsigned binding;
    Storage storage;
    size_t offset = 0, size = 0;
};
struct Capabilities {
    std::string vendor, name;
    BindingLimits bindings;
    Limits dispatch;
    uint64_t maxAllocation;
};
bool open();
bool available();
const Capabilities& capabilities();
std::vector<Executable> compile(const Package&, std::string& log);
Storage allocate(size_t bytes, const void* initial);

Ticket checkpoint(std::vector<Binding> resident = {});
Ticket rectangular(Storage src, Storage dst, Rect from, Rect to, const void* input, void* output);
Ticket write(Storage, size_t offset, size_t bytes, const void* source);
// src is null for fills. Public calls have already checked byte ranges and overlap.
Ticket moveBytes(Storage src, Storage dst, size_t from, size_t to, size_t size,
                 std::span<const std::byte> pattern = {});
Ticket read(Storage, size_t offset, size_t bytes, void* destination);
Ticket launch(Executable, std::vector<Binding>, unsigned binding, std::span<const std::byte> pod,
              Size groups, const void* owner = nullptr);
#ifdef CLWEBGPU_BATCH
bool flush() noexcept;
#endif
#ifdef CLWEBGPU_TRACE
uint64_t serialOf(const Ticket&);
#endif
EventState status(const Ticket&);
// After ordered publication or cancellation. Delivery waits for the API owner.
void notifyEvents() noexcept;
void abortSubmission() noexcept;

// Wait callbacks can outlive a throwing WaitAny. Revoke the pending work
// before the exception reaches a blocking caller or an event/queue wait.
template <class Wait> auto suspend(bool& active, Wait wait) {
    struct Reset {
        bool& active;
        ~Reset() { active = false; }
    } reset{active};
    active = true;
    try {
        return wait();
    } catch (...) {
        abortSubmission();
        throw;
    }
}
bool wait(const Ticket&);
bool shutdown();
} // namespace clwebgpu::gpu
