#include <CL/cl.h>
#include "idle.hpp"
#include "backend.hpp"
#include "trace.hpp"
#include "opencl.hpp"
#include "upload.hpp"
#include <algorithm>
#include <list>
#include <functional>
#include <cstring>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <type_traits>

using namespace clwebgpu;
namespace {
Registry registry;
bool busy = false;
size_t live = 0;

// A typed table checks opaque handles without dereferencing arbitrary pointers.
// Children hold shared ownership. A kernel argument only stores a weak reference.
template <class T> struct Object {
    inline static std::unordered_map<T*, std::weak_ptr<T>> handles;
    // One strong owner while there are application references. The weak
    // table also resolves parents still alive through their children.
    std::shared_ptr<T> application;
    T* key = nullptr;
#ifdef CLWEBGPU_TRACE
    unsigned id = 0;
#endif
    unsigned references = 1;
    Object() { ++live; }
    ~Object() {
        if (key) {
            CL_LOG(API, "destroy", "handle", {"id", id});
            handles.erase(key);
        }
        --live;
    }
};
#ifdef CLWEBGPU_TRACE
template <class T> unsigned traceId(T* h) {
    return T::handles.contains(h) ? h->id : 0;
}
#endif
template <class T> auto lookup(T* handle) {
    auto it = T::handles.find(handle);
    return it == T::handles.end() ? std::shared_ptr<T>{} : it->second.lock();
}
template <class T> T* publish(std::shared_ptr<T> obj) {
    auto handle = obj.get();
    T::handles.emplace(handle, obj);
    obj->key = handle;
    CL_TRACE(handle->id = ++trace::objects);
    CL_LOG(API, "create", "handle", {"id", handle->id}, {"refs", 1});
    handle->application = std::move(obj);
    return handle;
}
template <class T> cl_int retain(T* handle, cl_int error) {
    auto object = lookup(handle);
    if (!object) return error;
    if (!object->references++) object->application = object;
    CL_LOG(API, "retain", "handle", {"id", object->id}, {"refs", object->references});
    return CL_SUCCESS;
}
template <class T> cl_int release(T* handle, cl_int error) {
    auto object = lookup(handle);
    if (!object || !object->references) return error;
#ifdef CLWEBGPU_BATCH
    // Last application release implicitly flushes even if events still hold the queue.
    if constexpr (std::is_same_v<T, _cl_command_queue>)
        if (object->references == 1) gpu::flush();
#endif
    if (!--object->references) {
        if constexpr (std::is_same_v<T,_cl_mem>) object->abandon();
        object->application.reset();
    }
    CL_LOG(API, "release", "handle", {"id", object->id}, {"refs", object->references});
    return CL_SUCCESS;
}

// Reject reentry while Asyncify or a buffer retirement owns the runtime.
template <class F> cl_int invoke(F fn) noexcept {
    if (busy) return CL_INVALID_OPERATION;
    busy = true;
    struct Reset {
        ~Reset() { busy = false; gpu::notifyEvents(); }
    } reset;
    try {
        return fn();
    } catch (const std::bad_alloc&) {
        return CL_OUT_OF_HOST_MEMORY;
    } catch (...) {
        return CL_OUT_OF_RESOURCES;
    }
}
template <class T, class F> T* create(cl_int* error, F init) noexcept {
    T* handle = nullptr;
    cl_int status = invoke([&]() -> cl_int {
        auto obj = std::make_shared<T>();
        auto code = init(*obj);
        if (code == CL_SUCCESS) handle = publish(std::move(obj));
        return code;
    });
    CL_TRACE(trace::current->result(status));
    if (error) *error = status;
    return handle;
}
struct Info {
    size_t capacity;
    void* out;
    size_t* actual;
    cl_int copy(const void* data, size_t n) const {
        if (out && capacity < n) return CL_INVALID_VALUE;
        if (actual) *actual = n;
        if (out) std::memcpy(out, data, n);
        return CL_SUCCESS;
    }
    cl_int text(const char* s) const { return copy(s, std::strlen(s) + 1); }
    template <class T> cl_int value(T v) const { return copy(&v, sizeof(v)); }
};
} // namespace

struct _cl_platform_id {
} platform;
struct _cl_device_id {
} device;
namespace {
// The single platform and its one root device expose the same, empty
// extension set. Resolve only explicitly registered extension entry points.
// Never search the process, the Wasm export table or the AOT kernel registry.
struct ExtensionDirectory {
    struct Entry {
        std::string_view symbol;
        void* address;
    };
    const char* names;
    std::span<const Entry> functions;
    void* find(cl_platform_id owner, const char* name) const noexcept {
        if (owner != &platform || !name) return nullptr;
        for (const auto& entry : functions)
            if (entry.symbol == name) return entry.address;
        return nullptr;
    }
};
constexpr ExtensionDirectory extensions{"", {}};
} // namespace
struct _cl_context : Object<_cl_context> {
    // NULL, an explicit terminator, or the sole supported platform pair.
    std::array<cl_context_properties, 3> properties{};
    size_t propertyCount = 0;
};
struct _cl_command_queue : Object<_cl_command_queue> {
    std::shared_ptr<_cl_context> context;
    gpu::Ticket tail;
    std::weak_ptr<_cl_event> held;
    bool rejected=false;
};
// Each view gets a separate lifetime even when two handles share storage.
// Commands retain the aliasing Storage pointer, never the public handle.
// A child holds its parent's alias until its own notifications have finished.
struct MemoryRetirement {
    struct Hook {
        void (CL_CALLBACK *notify)(cl_mem, void*);
        void* data;
    };
    gpu::Storage backing;
    cl_mem token;
    std::vector<Hook> callbacks;
    MemoryRetirement(gpu::Storage storage, cl_mem handle) : backing(std::move(storage)), token(handle) {}
    ~MemoryRetirement() {
        const bool previous = std::exchange(busy, true);
        for (auto it = callbacks.rbegin(); it != callbacks.rend(); ++it)
            it->notify(token, it->data);
        busy = previous;
    }
};
// Private staging experiment. A command's aliasing Storage owns the lease
// as well as the original (possibly child) allocation. Keeping the ticket in
// a distinct object avoids a ticket -> owner -> ticket cycle.
struct MapBytes {
    gpu::Storage storage;
    std::unique_ptr<std::byte[]> data;
    void* aligned;
    // The module has one non-reentrant owner. Track the actual lease,
    // including a command retaining it after the application releases a view.
    inline static MapBytes* first=nullptr;
    MapBytes *before=nullptr, *after=nullptr;
    size_t capacity;
    MapBytes(const MapBytes&)=delete;
    MapBytes& operator=(const MapBytes&)=delete;
    static bool overlaps(uintptr_t address, size_t n) {
        for (auto p=first;p;p=p->after) {
            const auto start=reinterpret_cast<uintptr_t>(p->aligned);
            if (address<start ? start-address<n : address-start<p->capacity) return true;
        }
        return false;
    }
    static bool overlaps(const void* host, const Rect& r) {
        if (!first) return false;
        // plan_rect has checked the complete host range, including pitch.
        const auto base=reinterpret_cast<uintptr_t>(host);
        for (size_t i=0;i<r.rows;++i)
            if (overlaps(base+r.at(i),r.width)) return true;
        return false;
    }
    MapBytes(gpu::Storage target, size_t length) : storage(std::move(target)) {
        constexpr size_t padding = gpu::bindingAlignment - 1;
        if (length > SIZE_MAX - padding) throw std::bad_alloc{};
        size_t available = length + padding;
        data = std::make_unique<std::byte[]>(available);
        void* start = data.get();
        aligned = std::align(gpu::bindingAlignment, length, start, available);
        if (!aligned) throw std::bad_alloc{};
        capacity=length;
        after=first;
        if (after) after->before=this;
        first=this;
    }
    ~MapBytes() {
        if (before) before->after=after;
        else first=after;
        if (after) after->before=before;
    }
};
struct Window {
    cl_mem view;
    size_t begin, size;
    bool writes;
    std::shared_ptr<MapBytes> bytes;
    gpu::Ticket ready;
    std::shared_ptr<_cl_event> gate{};
    bool unmapping = false;
};
struct _cl_mem : Object<_cl_mem> {
    std::shared_ptr<_cl_context> context;
    cl_mem_flags flags;
    static constexpr cl_mem_flags kernelModes = CL_MEM_READ_WRITE | CL_MEM_READ_ONLY | CL_MEM_WRITE_ONLY;
    static constexpr cl_mem_flags hostModes = CL_MEM_HOST_NO_ACCESS | CL_MEM_HOST_READ_ONLY | CL_MEM_HOST_WRITE_ONLY;
    static bool conflictingModes(cl_mem_flags value) {
        const auto multiple = [](cl_mem_flags x) { return x && (x & (x - 1)); };
        return multiple(value & kernelModes) || multiple(value & hostModes);
    }
    bool permitsHost(bool writing) const {
        return !(flags & (CL_MEM_HOST_NO_ACCESS | (writing ? CL_MEM_HOST_READ_ONLY : CL_MEM_HOST_WRITE_ONLY)));
    }
    size_t size;
    std::shared_ptr<MemoryRetirement> retirement;
    gpu::Storage buffer;
    void bind(gpu::Storage data) {
        retirement = std::make_shared<MemoryRetirement>(std::move(data), this);
        buffer = gpu::Storage(retirement, retirement->backing.get());
    }
    std::shared_ptr<_cl_mem> parent;
    size_t offset = 0;
    // The root indexes all its views by absolute byte offsets. The view
    // pointer is compared only for identity and is never dereferenced.
    std::list<Window> active;
    auto& windows() { return parent ? parent->active : active; }
    void abandon() {
        // A child can outlive the last application reference to its root.
        // Invalidate only this owner's outstanding leases. Read tickets keep
        // their destinations alive even if the last view has gone away.
        windows().remove_if([this](const Window& w) { return w.view == this && !w.gate; });
    }
    ~_cl_mem() { abandon(); }
    cl_uint maps() {
        auto& all = windows();
        return static_cast<cl_uint>(std::count_if(all.begin(), all.end(),
                                                 [this](const Window& w){ return w.view == this && !w.unmapping; }));
    }
    // All callers pass validated absolute ranges. Never add two sizes
    // to compare the end of a region with the start of its neighbor.
    bool mapped(size_t first, size_t n, bool writing) {
        for (const Window& w : windows()) {
            if (!writing && !w.writes) continue;
            if (first < w.begin ? w.begin - first < n : first - w.begin < w.size) return true;
        }
        return false;
    }
    bool mapped(const Rect& r, bool writing) {
        if (!windows().empty()) {
            for (size_t i=0; i<r.rows; ++i) if (mapped(r.at(i),r.width,writing)) return true;
        }
        return false;
    }
    // Only complete root allocations can carry an observation. A mutation
    // through any view retires it before encoding can affect shared bytes.
    std::weak_ptr<const void> upload;
    void invalidate() { (parent ? parent.get() : this)->upload.reset(); }
};

namespace { bool reserved(cl_mem); }
std::optional<Upload> Upload::replace(cl_command_queue queue, cl_mem handle,
                                      std::span<const std::byte> bytes) {
    auto b = lookup(handle);
    if (busy || !b || b->parent || !b->references) return {};
    // A failed replacement must not leave its predecessor usable. Make a
    // unique copy even for identical contents, before any Asyncify suspension.
    b->upload.reset();
    if (reserved(handle)) return {};
    if (bytes.size() != b->size) return {};
    Upload copy(bytes);
    if (!copy.write(queue, handle)) return {};
    return copy;
}

bool Upload::write(cl_command_queue queue, cl_mem handle) const {
    auto b = lookup(handle);
    if (busy || !b || b->parent || !b->references || reserved(handle) || image->size() != b->size) return false;
    if (clEnqueueWriteBuffer(queue, handle, CL_TRUE, 0, image->size(), image->data(),
                             0, nullptr, nullptr) != CL_SUCCESS || !gpu::available()) return false;
    b->upload = image;
    return true;
}

bool Upload::current(cl_mem handle) const {
    auto b = lookup(handle);
    return !busy && image && b && b->references && !reserved(handle) && b->upload.lock() == image && gpu::available();
}
struct _cl_program : Object<_cl_program> {
    std::shared_ptr<_cl_context> context;
    std::string source, options, log, kernelNames;
    cl_build_status status = CL_BUILD_NONE;
    std::vector<Entry> entries;
    std::vector<gpu::Executable> pipelines;
    std::vector<Size> compiled; // ABI 2, ascending local width, variant-major pipelines
    unsigned kernels = 0;
};
struct _cl_kernel : Object<_cl_kernel> {
    std::shared_ptr<_cl_program> program;
    const Entry* entry;
    size_t entryIndex = 0;
    std::optional<Layout> layout;
    std::vector<std::weak_ptr<_cl_mem>> buffers;
    std::vector<bool> set;
    ~_cl_kernel() {
        if (program) --program->kernels;
    }
};
namespace {
cl_int initializeKernel(_cl_kernel& k, const std::shared_ptr<_cl_program>& p, size_t index) {
    const auto& entry = p->entries[index];
    k.layout = layout(entry, gpu::capabilities().bindings);
    if (!k.layout) return CL_INVALID_KERNEL_DEFINITION;
    k.entry = &entry;
    k.entryIndex = index;
    k.buffers.resize(entry.args.size());
    k.set.resize(entry.args.size());
    k.program = p;
    ++p->kernels;
    return CL_SUCCESS;
}
} // namespace

struct _cl_event : Object<_cl_event> {
    std::shared_ptr<_cl_command_queue> queue;
    gpu::Ticket ticket;
    cl_command_type type;
    cl_int phase=CL_QUEUED;
    bool hostBlocked=false;
    bool reservedOrder=false;
    std::shared_ptr<_cl_context> host;
};

namespace {
using Signal = std::shared_ptr<_cl_event>;
cl_int observed(const Signal& e) {
    if (!e->ticket) return e->phase;
    switch (gpu::status(e->ticket)) {
    case EventState::failed: return CL_OUT_OF_RESOURCES;
    case EventState::complete: return CL_COMPLETE;
    case EventState::running: return CL_RUNNING;
    case EventState::queued: return CL_QUEUED;
    default: return CL_SUBMITTED;
    }
}
std::shared_ptr<_cl_context> contextOf(const Signal& e) {
    return e->queue ? e->queue->context : e->host;
}
// Private trial. Every node only depends on older nodes in a monotonic
// admission list. Queue tails are weak so early release cannot form a cycle.
struct Pending {
    Signal event;
    std::vector<Signal> dependencies;
    gpu::Ticket predecessor;
    std::shared_ptr<_cl_mem> modified, source, view;
    std::shared_ptr<MapBytes> lease;
    std::function<gpu::Ticket()> submit;
};
constexpr size_t window = 64;
std::list<Pending> pending;
bool reserved(cl_mem root) {
    for (const auto& node : pending)
        if (node.modified.get() == root) return true;
    return false;
}
// Unsubmitted transfers on another queue are not ordered by the GPU FIFO.
// Conservatively reserve the whole allocation until submission unless the
// map explicitly waits on that command. Windows themselves use byte ranges.
bool conflicts(const _cl_command_queue& q, const _cl_mem& b, bool writes,
               cl_uint count, const cl_event* list) {
    const auto* root=b.parent ? b.parent.get() : &b;
    for (const auto& p : pending) {
        if (p.event->queue.get()==&q || p.event->ticket || p.lease) continue;
        if (p.modified.get()!=root && (!writes || p.source.get()!=root)) continue;
        if (!count || std::find(list,list+count,p.event.get())==list+count) return true;
    }
    return false;
}
bool holding(const _cl_command_queue& queue) {
    const auto tail = queue.held.lock();
    // Once submitted, the physical FIFO orders further commands. The
    // pending node still owns its lease through terminal completion.
    return tail && !tail->ticket && observed(tail) > CL_COMPLETE;
}
bool needsOwner(const Signal& e) {
    return e->host ? e->phase > CL_COMPLETE : !e->ticket && e->hostBlocked;
}

// Only an owned explicit entry may submit. No driver callback may enter
// WebGPU, wait, resume Asyncify, or signal an event. Topological order
// propagates failures without depending on wait-list order.
void progress(bool issue) noexcept {
    for (auto it = pending.begin(); it != pending.end();) {
        auto& p = *it;
        auto& e = p.event;
        if (!e->ticket) {
            bool running = false, failed = false;
            e->hostBlocked = false;
            for (const auto& dep : p.dependencies) {
                const auto value = observed(dep);
                failed |= value < CL_COMPLETE;
                running |= value > CL_COMPLETE;
                e->hostBlocked |= needsOwner(dep);
            }
            if (p.predecessor) {
                auto state = gpu::status(p.predecessor);
                failed |= state == EventState::failed;
                running |= state != EventState::complete;
            }
            if (failed) e->phase = CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST;
            else if (!gpu::available()) e->phase = CL_OUT_OF_RESOURCES;
            else if (issue && !running) {
                try {
                    e->ticket = p.submit();
                    if (!e->ticket) {
                        e->phase = CL_OUT_OF_RESOURCES;
                        gpu::abortSubmission();
                    } else e->queue->tail = e->ticket;
                } catch (...) {
                    e->phase = CL_OUT_OF_RESOURCES;
                    gpu::abortSubmission();
                }
            }
        }
        const auto code = observed(e);
        if (code > CL_COMPLETE) { ++it; continue; }
        if (code < CL_COMPLETE) e->queue->rejected = true;
        if (e == e->queue->held.lock()) {
            // A later host wait can fail before an earlier command becomes
            // runnable. Never lose the queue's surviving prefix in that case.
            e->queue->held.reset();
            if (code<CL_COMPLETE)
                for (auto prior=pending.begin(); prior!=it; ++prior)
                    if (prior->event->queue==e->queue) e->queue->held=prior->event;
        }
        // Match the exact reservation, never just an address, queue or offset.
        if (p.lease) {
            auto& all=p.view->windows();
            auto w=std::find_if(all.begin(),all.end(),[&](const Window& item) {
                return item.view==p.view.get() && item.bytes==p.lease && item.gate==e;
            });
            if (w!=all.end()) {
                if (code<CL_COMPLETE || w->unmapping || !p.view->references) all.erase(w);
                else { w->ready=e->ticket; w->gate.reset(); }
            }
        }
        e->hostBlocked = false;
        it = pending.erase(it);
    }
}

// Wait only on submitted ancestors of this request. Payload ownership is
// released when progress observes terminal completion. No hidden busy loop.
gpu::Ticket readyAncestor(const Signal& target) {
    if (target->ticket) return target->ticket;
    for (const auto& p : pending) if (p.event == target) {
        if (p.predecessor && gpu::status(p.predecessor) != EventState::complete) return p.predecessor;
        for (const auto& dep : p.dependencies)
            if (observed(dep) > CL_COMPLETE) return readyAncestor(dep);
    }
    return {};
}
cl_int drive(const Signal& event) {
    // Per node: a predecessor ticket, up to window distinct external
    // tickets and one submission. A successful wait retires at least one.
    for (size_t i=0; i<window*(window+2)+1; ++i) {
        progress(true);
        if (observed(event) < CL_COMPLETE) return CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST;
        if (observed(event) == CL_COMPLETE) return CL_SUCCESS;
        if (needsOwner(event)) return CL_INVALID_OPERATION;
        auto t = readyAncestor(event);
        if (!t) return CL_INVALID_OPERATION;
        if (!gpu::wait(t) || gpu::status(t)!=EventState::complete) {
            gpu::abortSubmission();
            progress(false);
            return CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST;
        }
    }
    return CL_OUT_OF_RESOURCES;
}

template <class Submit>
cl_int reserve(std::shared_ptr<_cl_command_queue> q, cl_event* out, cl_command_type type,
               cl_uint n, const cl_event* list, std::shared_ptr<_cl_mem> dst, Submit submit,
               std::shared_ptr<_cl_mem> src={}, std::shared_ptr<_cl_mem> view={},
               Window* lease=nullptr, std::list<Window>* staged=nullptr) {
    if (n > window || pending.size() >= window) return CL_OUT_OF_RESOURCES;
    auto e = std::make_shared<_cl_event>();
    e->queue=q;
    e->reservedOrder=true;
    e->type=type;
    std::list<Pending> reservation;
    auto& p = reservation.emplace_back();
    p.event=e;
    p.submit=std::move(submit);
    if (src) p.source=src->parent ? src->parent : src;
    if (lease) { p.view=view; p.lease=lease->bytes; }
    if (dst) p.modified=dst->parent ? dst->parent : dst;
    auto capture = [&](const Signal& dep) {
        if (std::find(p.dependencies.begin(),p.dependencies.end(),dep)==p.dependencies.end())
            p.dependencies.push_back(dep);
    };
    // A direct command can now follow an issued deferred ticket. Its
    // newer physical tail, not the old held node, orders the next reservation.
    if (auto tail = q->held.lock(); tail && !tail->ticket) capture(tail);
    else p.predecessor=q->tail;
    for (cl_uint i=0;i<n;++i) capture(lookup(list[i]));
    // Everything following handle registration is non-throwing.
    if (out) *out = publish(e);
    if (p.modified) p.modified->invalidate();
    if (lease) {
        lease->gate=e;
        lease->unmapping=!staged;
        if (staged) view->windows().splice(view->windows().end(),*staged);
    }
    q->held=e;
    pending.splice(pending.end(),reservation);
    progress(true);
    return CL_SUCCESS;
}

struct Notification {
    std::shared_ptr<_cl_event> event;
    cl_int trigger;
    void (CL_CALLBACK *callback)(cl_event, cl_int, void*);
    void* data;
};
std::list<Notification> notifications;
}

namespace {
// No payload, buffer, callback or queue pointer is captured by a wakeup.
// A stale token remains invalid across shutdown and instance replacement.
idle::Post poster=nullptr;
idle::Token serial=0, outstanding=0;
bool posting=false, paused=false, replaced=false;
bool actionable() noexcept {
    for (const auto& sub : notifications)
        if (observed(sub.event)<=sub.trigger) return true;
    for (const auto& p : pending) {
        if (p.event->ticket) {
            if (observed(p.event)<=CL_COMPLETE) return true;
            continue;
        }
        if (!gpu::available()) return true;
        bool ready=true;
        for (const auto& e:p.dependencies) {
            const auto phase=observed(e);
            if (phase<CL_COMPLETE) return true;
            if (phase>CL_COMPLETE) ready=false;
        }
        if (p.predecessor) {
            const auto phase=gpu::status(p.predecessor);
            if (phase==EventState::failed) return true;
            if (phase!=EventState::complete) ready=false;
        }
        if (ready) return true;
    }
    return false;
}
void request() noexcept {
    if (!poster || paused || busy || outstanding || !actionable()) return;
    // Never wrap or recycle a token. Exhaustion is fail-stop and private.
    if (serial==UINT64_MAX) return;
    outstanding=++serial;
    busy=true; posting=true;
    poster(outstanding);
    posting=false; busy=false;
}
void deliver() noexcept {
    for (auto it=notifications.begin();it!=notifications.end();) {
        const auto code=observed(it->event);
        if (code>it->trigger) { ++it; continue; }
        auto entry=std::move(*it);
        it=notifications.erase(it);
        entry.callback(entry.event.get(),code<0?code:entry.trigger,entry.data);
    }
}
}
bool clwebgpu::idle::attach(Post fn) noexcept {
    if (!fn || poster || busy || live || !pending.empty() || !notifications.empty()) return false;
    poster=fn;
    return true;
}
bool clwebgpu::idle::pause(bool value) noexcept {
    if (!poster || busy) return false;
    paused=value;
    if (!paused) request();
    return true;
}
namespace clwebgpu::idle {
// Only after the owner has identified the exact timer/message that was
// canceled. A single replacement is allowed between accepted turns.
bool revokeAndPost(Token token) noexcept {
    if (!token || token!=outstanding || !poster || posting || busy || paused ||
        replaced || serial==UINT64_MAX || !actionable()) return false;
    replaced=true;
    outstanding=0;
    request();
    return outstanding!=0;
}
}
bool clwebgpu::idle::run(Token token) noexcept {
    if (!token || token!=outstanding || !poster || posting) return false;
    outstanding=0;
    // A dispatch while a wait owns the stack is consumed without work.
    // The invoke guard requests a fresh turn after its stack is available.
    if (busy || paused) return false;
    replaced=false;
    busy=true;
    progress(true);
    deliver();
    busy=false;
    request();
    return true;
}
void clwebgpu::gpu::notifyEvents() noexcept {
    if (busy || (notifications.empty() && pending.empty())) return;
    if (poster) { request(); return; }
    busy=true;
    progress(false);
    deliver();
    busy=false;
}

bool clwebgpu::install(Package p) {
    return registry.add(std::move(p));
}
bool clwebgpu::shutdown() {
    if (busy) return false;
    if (poster) {
        if (live || !pending.empty() || !notifications.empty()) return false;
        if (!gpu::shutdown()) return false;
        poster=nullptr;
        paused=false;
        replaced=false;
        outstanding=0;
        return true;
    }
    if (!pending.empty()) {
        if (invoke([]() -> cl_int {
            while (!pending.empty()) {
                auto target=pending.front().event;
                if (auto rc=drive(target)) return rc;
            }
            return CL_SUCCESS;
        })) return false;
    }
    // No application handle is required to keep an outstanding callback
    // alive. Drain its ticket before the last queue can retire.
    if (!notifications.empty()) {
        const auto result = invoke([] {
            try {
                for (const auto& item : notifications) {
                    if (!item.event->ticket) return CL_INVALID_OPERATION;
                    if (!gpu::wait(item.event->ticket)) {
                        gpu::abortSubmission();
                        return CL_OUT_OF_RESOURCES;
                    }
                }
            } catch (...) {
                gpu::abortSubmission();
                throw;
            }
            return CL_SUCCESS;
        });
        if (result != CL_SUCCESS) {
            if (!live) gpu::shutdown();
            return false;
        }
        if (!notifications.empty()) return false;
    }
    return !live && gpu::shutdown();
}

extern "C" {
cl_int clGetPlatformIDs(cl_uint n, cl_platform_id* ids, cl_uint* count) {
    CL_CALL({"n", n});
    if ((!ids && !count) || (ids && !n)) return CL_RESULT(CL_INVALID_VALUE);
    if (ids) *ids = &platform;
    if (count) *count = 1;
    return CL_RESULT(CL_SUCCESS);
}
cl_int clGetPlatformInfo(cl_platform_id id, cl_platform_info key, size_t n, void* out, size_t* actual) {
    CL_CALL({"key", key}, {"n", n});
    if (id != &platform) return CL_RESULT(CL_INVALID_PLATFORM);
    Info info{n, out, actual};
    switch (key) {
    case CL_PLATFORM_NAME:
        return CL_RESULT(info.text("OpenCL-WebGPU"));
    case CL_PLATFORM_VENDOR:
        return CL_RESULT(info.text("OpenCL-WebGPU project"));
    case CL_PLATFORM_VERSION:
        return CL_RESULT(info.text("Experimental OpenCL C API subset (AOT)"));
    case CL_PLATFORM_EXTENSIONS:
        return CL_RESULT(info.text(extensions.names));
    default:
        return CL_RESULT(CL_INVALID_VALUE);
    }
}
void* clGetExtensionFunctionAddressForPlatform(cl_platform_id id, const char* name) {
    CL_CALL({"platform", id == &platform}, {"named", name != nullptr});
    return extensions.find(id, name);
}
void* clGetExtensionFunctionAddress(const char* name) {
    CL_CALL({"named", name != nullptr});
    return extensions.find(&platform, name);
}
cl_int clGetDeviceIDs(cl_platform_id id, cl_device_type type, cl_uint n, cl_device_id* ids, cl_uint* count) {
    CL_CALL({"type", type}, {"n", n});
    return CL_RESULT(invoke([&] {
        if (id && id != &platform) return CL_INVALID_PLATFORM;
        if ((!ids && !count) || (ids && !n)) return CL_INVALID_VALUE;
        constexpr auto valid = CL_DEVICE_TYPE_GPU | CL_DEVICE_TYPE_CPU | CL_DEVICE_TYPE_DEFAULT |
                               CL_DEVICE_TYPE_CUSTOM | CL_DEVICE_TYPE_ACCELERATOR;
        if (!type || (type != CL_DEVICE_TYPE_ALL && (type & ~cl_device_type(valid))))
            return CL_INVALID_DEVICE_TYPE;
        if (count) *count = 0;
        if (!(type & (CL_DEVICE_TYPE_GPU | CL_DEVICE_TYPE_DEFAULT)) || !gpu::open())
            return CL_DEVICE_NOT_FOUND;
        if (count) *count = 1;
        if (ids) *ids = &device;
        return CL_SUCCESS;
    }));
}
cl_int clGetDeviceInfo(cl_device_id id, cl_device_info key, size_t n, void* out, size_t* actual) {
    CL_CALL({"key", key}, {"n", n});
    if (id != &device) return CL_RESULT(CL_INVALID_DEVICE);
    Info info{n, out, actual};
    const auto& caps = gpu::capabilities();
    switch (key) {
    case CL_DEVICE_MEM_BASE_ADDR_ALIGN:
        return CL_RESULT(info.value<cl_uint>(gpu::bindingAlignment * 8));
    case CL_DEVICE_TYPE:
        return CL_RESULT(info.value<cl_device_type>(CL_DEVICE_TYPE_GPU));
    case CL_DEVICE_PLATFORM:
        return CL_RESULT(info.value(&platform));
    case CL_DEVICE_NAME:
        return CL_RESULT(info.text(caps.name.c_str()));
    case CL_DEVICE_VENDOR:
        return CL_RESULT(info.text(caps.vendor.c_str()));
    case CL_DEVICE_VERSION:
        return CL_RESULT(info.text("Experimental OpenCL C API subset (AOT)"));
    case CL_DEVICE_EXTENSIONS:
        return CL_RESULT(info.text(extensions.names));
    case CL_DEVICE_BUILT_IN_KERNELS:
        return CL_RESULT(info.text(""));
    // This root is never partitioned. List-valued queries use a single
    // terminating property with the ABI's actual property width.
    case CL_DEVICE_PARENT_DEVICE:
        return CL_RESULT(info.value<cl_device_id>(nullptr));
    case CL_DEVICE_REFERENCE_COUNT:
        return CL_RESULT(info.value<cl_uint>(1));
    case CL_DEVICE_PARTITION_MAX_SUB_DEVICES:
        return CL_RESULT(info.value<cl_uint>(0));
    case CL_DEVICE_PARTITION_AFFINITY_DOMAIN:
        return CL_RESULT(info.value<cl_device_affinity_domain>(0));
    case CL_DEVICE_PARTITION_PROPERTIES:
    case CL_DEVICE_PARTITION_TYPE:
        return CL_RESULT(info.value<cl_device_partition_property>(0));
    case CL_DEVICE_AVAILABLE:
        return CL_RESULT(info.value<cl_bool>(gpu::available()));
    case CL_DEVICE_COMPILER_AVAILABLE:
    case CL_DEVICE_LINKER_AVAILABLE:
    case CL_DEVICE_IMAGE_SUPPORT:
        return CL_RESULT(info.value<cl_bool>(CL_FALSE));
    // Keep all OpenCL 1.2 image limits consistent with CL_DEVICE_IMAGE_SUPPORT.
    // Backend texture limits do not describe objects this runtime can expose.
    case CL_DEVICE_MAX_READ_IMAGE_ARGS:
    case CL_DEVICE_MAX_WRITE_IMAGE_ARGS:
    case CL_DEVICE_MAX_SAMPLERS:
        return CL_RESULT(info.value<cl_uint>(0));
    case CL_DEVICE_IMAGE2D_MAX_WIDTH:
    case CL_DEVICE_IMAGE2D_MAX_HEIGHT:
    case CL_DEVICE_IMAGE3D_MAX_WIDTH:
    case CL_DEVICE_IMAGE3D_MAX_HEIGHT:
    case CL_DEVICE_IMAGE3D_MAX_DEPTH:
    case CL_DEVICE_IMAGE_MAX_BUFFER_SIZE:
    case CL_DEVICE_IMAGE_MAX_ARRAY_SIZE:
        return CL_RESULT(info.value<size_t>(0));
    case CL_DEVICE_LOCAL_MEM_SIZE:
        return CL_RESULT(info.value<cl_ulong>(caps.bindings.maxWorkgroupBytes));
    case CL_DEVICE_MAX_MEM_ALLOC_SIZE:
        return CL_RESULT(info.value<cl_ulong>(caps.maxAllocation));
    case CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS:
    case CL_DEVICE_MAX_WORK_ITEM_SIZES:
    case CL_DEVICE_MAX_WORK_GROUP_SIZE:
        return CL_RESULT(invoke([&] {
            const auto profile = registry.workGroupCaps(caps.bindings, caps.dispatch);
            if (key == CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS) return info.value<cl_uint>(profile.dimensions);
            if (key == CL_DEVICE_MAX_WORK_GROUP_SIZE) return info.value(profile.invocations);
            return info.copy(profile.axes.data(), profile.dimensions * sizeof(size_t));
        }));
    case CL_DEVICE_QUEUE_PROPERTIES:
        return CL_RESULT(info.value<cl_command_queue_properties>(0));
    default:
        return CL_RESULT(CL_INVALID_VALUE);
    }
}
cl_int clRetainDevice(cl_device_id id) {
    CL_CALL();
    return CL_RESULT(id == &device ? CL_SUCCESS : CL_INVALID_DEVICE);
}
cl_int clReleaseDevice(cl_device_id id) {
    CL_CALL();
    return CL_RESULT(id == &device ? CL_SUCCESS : CL_INVALID_DEVICE);
}

cl_context clCreateContext(const cl_context_properties* props, cl_uint n, const cl_device_id* ids,
                           void(CL_CALLBACK* notify)(const char*, const void*, size_t, void*), void* data,
                           cl_int* error) {
    CL_CALL({"n", n});
    return create<_cl_context>(error, [&](auto& context) {
        if (!ids || n != 1 || (!notify && data)) return CL_INVALID_VALUE;
        if (notify) return CL_INVALID_OPERATION;
        if (props && *props) {
            if (props[0] != CL_CONTEXT_PLATFORM || props[2]) return CL_INVALID_PROPERTY;
            if (props[1] != reinterpret_cast<cl_context_properties>(&platform)) return CL_INVALID_PLATFORM;
        }
        if (*ids != &device) return CL_INVALID_DEVICE;
        if (props) {
            context.propertyCount = *props ? 3 : 1;
            std::copy_n(props, context.propertyCount, context.properties.begin());
        }
        return gpu::available() ? CL_SUCCESS : CL_DEVICE_NOT_AVAILABLE;
    });
}
cl_context clCreateContextFromType(const cl_context_properties* props, cl_device_type type,
    void(CL_CALLBACK* notify)(const char*, const void*, size_t, void*), void* data, cl_int* error) {
    CL_CALL({"type",type});
    if (props && *props && (props[0] != CL_CONTEXT_PLATFORM || props[2] ||
                            props[1] != reinterpret_cast<cl_context_properties>(&platform))) {
        const auto code = props[0] != CL_CONTEXT_PLATFORM || props[2] ? CL_INVALID_PROPERTY : CL_INVALID_PLATFORM;
        if (error) *error = code;
        CL_TRACE(trace::current->result(code));
        return nullptr;
    }
    cl_device_id selected;
    cl_int status = clGetDeviceIDs(&platform,type,1,&selected,nullptr);
    cl_context context = nullptr;
    if (status == CL_SUCCESS)
        context = clCreateContext(props,1,&selected,notify,data,&status);
    if (error) *error = status;
    CL_TRACE(trace::current->result(status));
    return context;
}

cl_int clGetContextInfo(cl_context ctx, cl_context_info key, size_t n, void* out, size_t* actual) {
    CL_CALL({"ctx",traceId(ctx)}, {"key",key});
    const auto context = lookup(ctx);
    if (!context) return CL_RESULT(CL_INVALID_CONTEXT);
    Info info{n,out,actual};
    switch (key) {
    case CL_CONTEXT_REFERENCE_COUNT: return CL_RESULT(info.value<cl_uint>(context->references));
    case CL_CONTEXT_PROPERTIES:
        return CL_RESULT(info.copy(context->properties.data(), context->propertyCount * sizeof(cl_context_properties)));
    case CL_CONTEXT_DEVICES: return CL_RESULT(info.value<cl_device_id>(&device));
    case CL_CONTEXT_NUM_DEVICES: return CL_RESULT(info.value<cl_uint>(1));
    default: return CL_RESULT(CL_INVALID_VALUE);
    }
}

cl_command_queue clCreateCommandQueue(cl_context ctx, cl_device_id id, cl_command_queue_properties props,
                                      cl_int* error) {
    CL_CALL({"ctx", traceId(ctx)}, {"props", props});
    return create<_cl_command_queue>(error, [&](auto& q) {
        if (!(q.context = lookup(ctx))) return CL_INVALID_CONTEXT;
        if (id != &device) return CL_INVALID_DEVICE;
        if (props &
            ~cl_command_queue_properties(CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE | CL_QUEUE_PROFILING_ENABLE))
            return CL_INVALID_VALUE;
        if (props) return CL_INVALID_QUEUE_PROPERTIES;
        return CL_SUCCESS;
    });
}
cl_int clGetCommandQueueInfo(cl_command_queue handle, cl_command_queue_info key, size_t n,
                             void* out, size_t* actual) {
    CL_CALL({"handle", traceId(handle)}, {"key", key}, {"n", n});
    auto q = lookup(handle);
    if (!q) return CL_RESULT(CL_INVALID_COMMAND_QUEUE);
    Info info{n, out, actual};
    switch (key) {
    case CL_QUEUE_CONTEXT: return CL_RESULT(info.value<cl_context>(q->context.get()));
    // Creation admits exactly this device and the empty property mask.
    case CL_QUEUE_DEVICE: return CL_RESULT(info.value<cl_device_id>(&device));
    case CL_QUEUE_PROPERTIES: return CL_RESULT(info.value<cl_command_queue_properties>(0));
    case CL_QUEUE_REFERENCE_COUNT: return CL_RESULT(info.value<cl_uint>(q->references));
    default: return CL_RESULT(CL_INVALID_VALUE);
    }
}
cl_int clGetSupportedImageFormats(cl_context handle, cl_mem_flags flags, cl_mem_object_type type,
                                   cl_uint entries, cl_image_format* formats, cl_uint* count) {
    CL_CALL({"ctx", traceId(handle)}, {"flags", flags}, {"type", type}, {"entries", entries});
    if (!lookup(handle)) return CL_RESULT(CL_INVALID_CONTEXT);
    switch (type) {
    case CL_MEM_OBJECT_IMAGE1D:
    case CL_MEM_OBJECT_IMAGE1D_BUFFER:
    case CL_MEM_OBJECT_IMAGE1D_ARRAY:
    case CL_MEM_OBJECT_IMAGE2D:
    case CL_MEM_OBJECT_IMAGE2D_ARRAY:
    case CL_MEM_OBJECT_IMAGE3D:
        break;
    default:
        return CL_RESULT(CL_INVALID_VALUE);
    }
    constexpr cl_mem_flags storage = CL_MEM_USE_HOST_PTR | CL_MEM_ALLOC_HOST_PTR | CL_MEM_COPY_HOST_PTR;
    if ((flags & ~(_cl_mem::kernelModes | _cl_mem::hostModes | storage)) || _cl_mem::conflictingModes(flags) ||
        ((flags & CL_MEM_USE_HOST_PTR) && (flags & (CL_MEM_COPY_HOST_PTR | CL_MEM_ALLOC_HOST_PTR))) ||
        (formats && !entries))
        return CL_RESULT(CL_INVALID_VALUE);
    // The single device supports zero formats. Both destinations are optional.
    // Never write a placeholder descriptor, even if the caller has room for one.
    if (count) *count = 0;
    return CL_RESULT(CL_SUCCESS);
}
cl_mem clCreateBuffer(cl_context ctx, cl_mem_flags flags, size_t n, void* ptr, cl_int* error) {
    CL_CALL({"ctx", traceId(ctx)}, {"flags", flags}, {"n", n});
    return create<_cl_mem>(error, [&](auto& b) {
        if (!(b.context = lookup(ctx))) return CL_INVALID_CONTEXT;
        if (_cl_mem::conflictingModes(flags) ||
            (flags & ~(_cl_mem::kernelModes | _cl_mem::hostModes | CL_MEM_COPY_HOST_PTR | CL_MEM_USE_HOST_PTR)) ||
            ((flags & CL_MEM_USE_HOST_PTR) && (flags & CL_MEM_COPY_HOST_PTR)))
            return CL_INVALID_VALUE;
        if (!n || n % 4 || n > gpu::capabilities().maxAllocation) return CL_INVALID_BUFFER_SIZE;
        if (bool(ptr) != bool(flags & (CL_MEM_COPY_HOST_PTR | CL_MEM_USE_HOST_PTR)))
            return CL_INVALID_HOST_PTR;
        if (flags & CL_MEM_USE_HOST_PTR) return CL_INVALID_OPERATION;
        if (!gpu::available()) return CL_DEVICE_NOT_AVAILABLE;
        b.size = n;
        b.flags = flags;
        b.bind(gpu::allocate(n, ptr));
        return b.buffer ? CL_SUCCESS : CL_MEM_OBJECT_ALLOCATION_FAILURE;
    });
}
cl_mem clCreateSubBuffer(cl_mem handle, cl_mem_flags flags, cl_buffer_create_type type,
                         const void* data, cl_int* error) {
    CL_CALL({"parent",traceId(handle)},{"flags",flags},{"type",type});
    return create<_cl_mem>(error, [&](auto& view) {
        auto root = lookup(handle);
        if (!root || root->parent) return CL_INVALID_MEM_OBJECT;
        constexpr auto access = _cl_mem::kernelModes, host = _cl_mem::hostModes;
        if (type != CL_BUFFER_CREATE_TYPE_REGION || !data || (flags & ~(access | host)) ||
            _cl_mem::conflictingModes(flags)) return CL_INVALID_VALUE;
        // Kernel and host restrictions inherit independently. Neither may be widened.
        const auto kernelMode = flags & access, hostMode = flags & host;
        if (kernelMode && (root->flags & (CL_MEM_READ_ONLY | CL_MEM_WRITE_ONLY)) &&
            kernelMode != (root->flags & access)) return CL_INVALID_VALUE;
        if (hostMode && (root->flags & host) && hostMode != CL_MEM_HOST_NO_ACCESS &&
            hostMode != (root->flags & host)) return CL_INVALID_VALUE;
        const auto [origin, size] = *static_cast<const cl_buffer_region*>(data);
        if (!size || size % 4) return CL_INVALID_BUFFER_SIZE;
        if (origin > root->size || size > root->size - origin) return CL_INVALID_VALUE;
        if (origin % gpu::bindingAlignment) return CL_MISALIGNED_SUB_BUFFER_OFFSET;
        view.context = root->context;
        view.bind(root->buffer);
        const auto replace = (kernelMode ? access : 0) | (hostMode ? host : 0);
        view.flags = (root->flags & ~replace) | flags;
        view.offset = origin;
        view.size = size;
        view.parent = std::move(root);
        return CL_SUCCESS;
    });
}
cl_int clSetMemObjectDestructorCallback(cl_mem handle, void (CL_CALLBACK *notify)(cl_mem, void*), void* data) {
    CL_CALL({"handle", traceId(handle)});
    return CL_RESULT(invoke([&] {
        auto b = lookup(handle);
        if (!b) return CL_INVALID_MEM_OBJECT;
        if (!notify) return CL_INVALID_VALUE;
        b->retirement->callbacks.push_back({notify, data});
        return CL_SUCCESS;
    }));
}
cl_int clGetMemObjectInfo(cl_mem handle, cl_mem_info key, size_t n, void* out, size_t* actual) {
    CL_CALL({"handle", traceId(handle)}, {"key", key}, {"n", n});
    auto b = lookup(handle);
    if (!b) return CL_RESULT(CL_INVALID_MEM_OBJECT);
    Info info{n, out, actual};
    switch (key) {
    case CL_MEM_TYPE: return CL_RESULT(info.value<cl_mem_object_type>(CL_MEM_OBJECT_BUFFER));
    case CL_MEM_FLAGS: return CL_RESULT(info.value<cl_mem_flags>(b->flags));
    case CL_MEM_SIZE: return CL_RESULT(info.value<size_t>(b->size));
    case CL_MEM_CONTEXT: return CL_RESULT(info.value<cl_context>(b->context.get()));
    case CL_MEM_REFERENCE_COUNT: return CL_RESULT(info.value<cl_uint>(b->references));
    // COPY_HOST_PTR copies data without keeping a
    // host mapping. Internal staging maps are never application mappings.
    case CL_MEM_HOST_PTR: return CL_RESULT(info.value<void*>(nullptr));
    case CL_MEM_MAP_COUNT: return CL_RESULT(info.value(b->maps()));
    case CL_MEM_ASSOCIATED_MEMOBJECT: return CL_RESULT(info.value<cl_mem>(b->parent.get()));
    case CL_MEM_OFFSET: return CL_RESULT(info.value<size_t>(b->offset));
    default: return CL_RESULT(CL_INVALID_VALUE);
    }
}
// The compiler lives entirely on the build host. A hint to unload it
// cannot change a program, registry entry, pipeline or build option.
cl_int clUnloadPlatformCompiler(cl_platform_id id) {
    CL_CALL();
    return CL_RESULT(id == &platform ? CL_SUCCESS : CL_INVALID_PLATFORM);
}
cl_int clUnloadCompiler() {
    CL_CALL();
    return CL_RESULT(CL_SUCCESS);
}
cl_program clCreateProgramWithSource(cl_context ctx, cl_uint n, const char** strings, const size_t* lengths,
                                     cl_int* error) {
    CL_CALL({"ctx", traceId(ctx)}, {"n", n});
    return create<_cl_program>(error, [&](auto& p) {
        if (!(p.context = lookup(ctx))) return CL_INVALID_CONTEXT;
        auto bytes = concatenate(n, strings, lengths);
        if (!bytes) return CL_INVALID_VALUE;
        p.source = std::move(*bytes);
        return CL_SUCCESS;
    });
}
cl_int clBuildProgram(cl_program handle, cl_uint n, const cl_device_id* ids, const char* options,
                      void(CL_CALLBACK* notify)(cl_program, void*), void* data) {
    CL_CALL({"handle", traceId(handle)}, {"n", n});
    return CL_RESULT(invoke([&] {
        auto p = lookup(handle);
        if (!p) return CL_INVALID_PROGRAM;
        if (n > 1 || bool(n) != bool(ids) || (!notify && data)) return CL_INVALID_VALUE;
        if (ids && *ids != &device) return CL_INVALID_DEVICE;
        if (notify || p->kernels) return CL_INVALID_OPERATION;
        if (!gpu::available()) return CL_DEVICE_NOT_AVAILABLE;
        p->status = CL_BUILD_ERROR;
        p->entries.clear();
        p->kernelNames.clear();
        p->pipelines.clear();
        p->compiled.clear();
        p->options = options ? options : "";
        auto package = registry.find(p->source, p->options);
        CL_LOG(COMPILER, "lookup", "registry", {"program", p->id}, {"bytes", p->source.size()},
               {"optionsBytes", p->options.size()}, {"match", bool(package)});
        if (!package) {
            if (!p->options.empty() || registry.hasSource(p->source)) {
                p->log = "Unsupported build options. Use the exact options registered for this source. [E_AOT_OPTIONS]";
                return CL_INVALID_BUILD_OPTIONS;
            }
            p->log = "Unknown exact source. Only ahead-of-time compiled packages are supported. Check opencl_add_program and exact source bytes. [E_AOT_SOURCE]";
            return CL_BUILD_PROGRAM_FAILURE;
        }
        if (!supported(*package, gpu::capabilities().bindings)) {
            p->log = "Unsupported ABI, layout, builtin, binding limit or workgroup memory requirement.";
            return CL_BUILD_PROGRAM_FAILURE;
        }
        // Public entry names in package order, once per entry, never per
        // workgroup variant. The list is visible only on a successful build.
        for (const auto& entry : package->entries) {
            if (!p->kernelNames.empty()) p->kernelNames += ';';
            p->kernelNames += entry.name;
        }
        if (package->version == 2) {
            for (auto& v : package->variants) {
                if (!dispatch(1, v.local, v.local, {}, gpu::capabilities().dispatch)) continue;
                package->wgsl = std::move(v.wgsl);
                for (auto& e : package->entries) e.local = v.local;
                auto built = gpu::compile(*package, p->log);
                if (built.size() != package->entries.size()) {
                    p->pipelines.clear();
                    p->compiled.clear();
                    return CL_BUILD_PROGRAM_FAILURE;
                }
                p->compiled.push_back(v.local);
                p->pipelines.insert(p->pipelines.end(), built.begin(), built.end());
            }
            if (p->compiled.empty()) {
                p->log = "E_LOCAL_SIZE No compiled variant fits this device.";
                return CL_BUILD_PROGRAM_FAILURE;
            }
            p->entries = std::move(package->entries);
            p->status = CL_BUILD_SUCCESS;
            return CL_SUCCESS;
        }
        for (const auto& e : package->entries) {
            if (!dispatch(e.dimensions, e.local, e.local, {}, gpu::capabilities().dispatch)) {
                p->log = "Frozen workgroup exceeds device limits.";
                return CL_BUILD_PROGRAM_FAILURE;
            }
        }
        p->pipelines = gpu::compile(*package, p->log);
        if (p->pipelines.size() != package->entries.size()) return CL_BUILD_PROGRAM_FAILURE;
        p->entries = std::move(package->entries);
        p->status = CL_BUILD_SUCCESS;
        return CL_SUCCESS;
    }));
}
cl_int clGetProgramInfo(cl_program handle, cl_program_info key, size_t n, void* out, size_t* actual) {
    CL_CALL({"program",traceId(handle)}, {"key",key});
    const auto p=lookup(handle);
    if (!p) return CL_RESULT(CL_INVALID_PROGRAM);
    Info info{n,out,actual};
    switch (key) {
    case CL_PROGRAM_REFERENCE_COUNT: return CL_RESULT(info.value<cl_uint>(p->references));
    case CL_PROGRAM_KERNEL_NAMES:
    case CL_PROGRAM_NUM_KERNELS:
        if (p->status != CL_BUILD_SUCCESS) return CL_RESULT(CL_INVALID_PROGRAM_EXECUTABLE);
        if (key == CL_PROGRAM_KERNEL_NAMES) return CL_RESULT(info.text(p->kernelNames.c_str()));
        return CL_RESULT(info.value<size_t>(p->entries.size()));
    case CL_PROGRAM_CONTEXT: return CL_RESULT(info.value<cl_context>(p->context.get()));
    case CL_PROGRAM_NUM_DEVICES: return CL_RESULT(info.value<cl_uint>(1));
    case CL_PROGRAM_DEVICES: return CL_RESULT(info.value<cl_device_id>(&device));
    case CL_PROGRAM_SOURCE: return CL_RESULT(info.copy(p->source.c_str(),p->source.size()+1));
    default: return CL_RESULT(CL_INVALID_VALUE);
    }
}

cl_int clGetProgramBuildInfo(cl_program handle, cl_device_id id, cl_program_build_info key, size_t n,
                             void* out, size_t* actual) {
    CL_CALL({"handle", traceId(handle)}, {"key", key}, {"n", n});
    auto p = lookup(handle);
    if (!p) return CL_RESULT(CL_INVALID_PROGRAM);
    if (id != &device) return CL_RESULT(CL_INVALID_DEVICE);
    Info info{n, out, actual};
    switch (key) {
    case CL_PROGRAM_BUILD_LOG:
        return CL_RESULT(info.text(p->log.c_str()));
    case CL_PROGRAM_BUILD_STATUS:
        return CL_RESULT(info.value(p->status));
    case CL_PROGRAM_BUILD_OPTIONS:
        return CL_RESULT(info.text(p->options.c_str()));
    default:
        return CL_RESULT(CL_INVALID_VALUE);
    }
}
cl_kernel clCreateKernel(cl_program handle, const char* name, cl_int* error) {
    CL_CALL({"handle", traceId(handle)});
    return create<_cl_kernel>(error, [&](auto& k) {
        auto p = lookup(handle);
        if (!p) return CL_INVALID_PROGRAM;
        if (p->status != CL_BUILD_SUCCESS) return CL_INVALID_PROGRAM_EXECUTABLE;
        if (!name) return CL_INVALID_VALUE;
        for (size_t i = 0; i < p->entries.size(); ++i)
            if (p->entries[i].name == name) return initializeKernel(k, p, i);
        return CL_INVALID_KERNEL_NAME;
    });
}
cl_int clCreateKernelsInProgram(cl_program handle, cl_uint capacity, cl_kernel* out, cl_uint* count) {
    CL_CALL({"handle", traceId(handle)}, {"capacity", capacity});
    return CL_RESULT(invoke([&]() -> cl_int {
        const auto p = lookup(handle);
        if (!p) return CL_INVALID_PROGRAM;
        if (p->status != CL_BUILD_SUCCESS) return CL_INVALID_PROGRAM_EXECUTABLE;
        const auto n = p->entries.size();
        if (out) {
            if (capacity < n) return CL_INVALID_VALUE;
            // A partial failure rolls back both published handles and the
            // live-kernel build lock. Don't touch caller storage until commit.
            auto undo = [](cl_kernel k) { release(k, CL_INVALID_KERNEL); };
            std::vector<std::unique_ptr<_cl_kernel, decltype(undo)>> pending(n);
            for (size_t i = 0; i < n; ++i) {
                auto k = std::make_shared<_cl_kernel>();
                if (auto error = initializeKernel(*k, p, i)) return error;
                pending[i].reset(publish(std::move(k)));
            }
            for (size_t i = 0; i < n; ++i) out[i] = pending[i].release();
        }
        if (count) *count = static_cast<cl_uint>(n);
        return CL_SUCCESS;
    }));
}
cl_int clSetKernelArg(cl_kernel handle, cl_uint i, size_t size, const void* value) {
    CL_CALL({"handle", traceId(handle)}, {"i", i}, {"size", size});
    return CL_RESULT(invoke([&] {
        auto k = lookup(handle);
        if (!k) return CL_INVALID_KERNEL;
        const auto& args = k->entry->args;
        if (i >= args.size()) return CL_INVALID_ARG_INDEX;
        const bool storage = args[i].kind == Kind::storage;
        if (size != (storage ? sizeof(cl_mem) : args[i].size)) return CL_INVALID_ARG_SIZE;
        if (!value) return CL_INVALID_ARG_VALUE;
        if (storage) {
            cl_mem id;
            std::memcpy(&id, value, sizeof(id));
            auto b = lookup(id);
            if (!b) return CL_INVALID_MEM_OBJECT;
            if (b->context != k->program->context) return CL_INVALID_CONTEXT;
            k->buffers[i] = b;
            CL_LOG(API, "argument", "storage", {"id", b->id}, {"ordinal", i}, {"binding", args[i].binding});
        } else {
            if (k->entry->raster && !validRasterArgument(i, {static_cast<const std::byte*>(value), size}))
                return CL_INVALID_ARG_VALUE;
            const auto& fixed = args[i].fixedWords;
            if (!fixed.empty()) {
                size = fixed.size() * sizeof(uint32_t);
                if (std::memcmp(value, fixed.data(), size)) return CL_INVALID_ARG_VALUE;
            }
            auto field = std::count_if(args.begin(), args.begin() + i,
                                       [](auto& a) { return a.kind == Kind::pod_ubo; });
            if (args[i].kind == Kind::pod_ubo && !k->layout->block.set(field, {static_cast<const std::byte*>(value), size}))
                return CL_INVALID_ARG_SIZE;
        }
        CL_LOG(COMPILER, "argument", k->entry->name.c_str(), {"ordinal", i}, {"group", args[i].group},
               {"binding", args[i].binding}, {"offset", args[i].offset}, {"size", args[i].size});
        k->set[i] = true;
        return CL_SUCCESS;
    }));
}
cl_int clGetKernelArgInfo(cl_kernel handle, cl_uint ordinal, cl_kernel_arg_info key,
                          size_t n, void* out, size_t* actual) {
    CL_CALL({"handle", traceId(handle)}, {"ordinal",ordinal}, {"key",key}, {"n",n});
    auto k=lookup(handle);
    if (!k) return CL_RESULT(CL_INVALID_KERNEL);
    const auto& e=*k->entry;
    if (ordinal>=e.args.size()) return CL_RESULT(CL_INVALID_ARG_INDEX);
    if (key!=CL_KERNEL_ARG_ADDRESS_QUALIFIER && key!=CL_KERNEL_ARG_ACCESS_QUALIFIER &&
        key!=CL_KERNEL_ARG_TYPE_NAME && key!=CL_KERNEL_ARG_TYPE_QUALIFIER && key!=CL_KERNEL_ARG_NAME)
        return CL_RESULT(CL_INVALID_VALUE);
    if (!e.automatic || e.automatic->argumentInfo.empty())
        return CL_RESULT(CL_KERNEL_ARG_INFO_NOT_AVAILABLE);
    const auto& arg=e.automatic->argumentInfo[ordinal];
    Info info{n,out,actual};
    switch (key) {
    case CL_KERNEL_ARG_ADDRESS_QUALIFIER:
        return CL_RESULT(info.value<cl_kernel_arg_address_qualifier>(
            e.args[ordinal].kind==Kind::storage?CL_KERNEL_ARG_ADDRESS_GLOBAL:CL_KERNEL_ARG_ADDRESS_PRIVATE));
    case CL_KERNEL_ARG_ACCESS_QUALIFIER:
        return CL_RESULT(info.value<cl_kernel_arg_access_qualifier>(CL_KERNEL_ARG_ACCESS_NONE));
    case CL_KERNEL_ARG_TYPE_NAME: return CL_RESULT(info.text(arg.typeName.c_str()));
    case CL_KERNEL_ARG_TYPE_QUALIFIER:
        return CL_RESULT(info.value<cl_kernel_arg_type_qualifier>(
            arg.pointeeConst?CL_KERNEL_ARG_TYPE_CONST:CL_KERNEL_ARG_TYPE_NONE));
    case CL_KERNEL_ARG_NAME: return CL_RESULT(info.text(arg.name.c_str()));
    default: return CL_RESULT(CL_INVALID_VALUE);
    }
}
cl_int clGetKernelInfo(cl_kernel handle, cl_kernel_info key, size_t n, void* out, size_t* actual) {
    CL_CALL({"handle", traceId(handle)}, {"key", key}, {"n", n});
    auto k = lookup(handle);
    if (!k) return CL_RESULT(CL_INVALID_KERNEL);
    Info info{n, out, actual};
    const auto& entry = *k->entry;
    switch (key) {
    case CL_KERNEL_FUNCTION_NAME: return CL_RESULT(info.text(entry.name.c_str()));
    case CL_KERNEL_NUM_ARGS: return CL_RESULT(info.value<cl_uint>(entry.args.size()));
    case CL_KERNEL_REFERENCE_COUNT: return CL_RESULT(info.value<cl_uint>(k->references));
    case CL_KERNEL_PROGRAM: return CL_RESULT(info.value<cl_program>(k->program.get()));
    case CL_KERNEL_CONTEXT: return CL_RESULT(info.value<cl_context>(k->program->context.get()));
    case CL_KERNEL_ATTRIBUTES:
        if (entry.automatic && entry.automatic->attributes)
            return CL_RESULT(info.text(entry.automatic->attributes->c_str()));
        return CL_RESULT(CL_INVALID_VALUE);
    default: return CL_RESULT(CL_INVALID_VALUE);
    }
}
cl_int clGetKernelWorkGroupInfo(cl_kernel handle, cl_device_id id, cl_kernel_work_group_info key, size_t n,
                                void* out, size_t* actual) {
    CL_CALL({"handle", traceId(handle)}, {"key", key}, {"n", n});
    auto k = lookup(handle);
    if (!k) return CL_RESULT(CL_INVALID_KERNEL);
    if (id && id != &device) return CL_RESULT(CL_INVALID_DEVICE);
    const auto& local = k->entry->local;
    Info info{n, out, actual};
    if (key == CL_KERNEL_LOCAL_MEM_SIZE)
        return CL_RESULT(info.value<cl_ulong>(k->entry->workgroupBytes()));
    if (key == CL_KERNEL_COMPILE_WORK_GROUP_SIZE && k->entry->automatic && !k->entry->automatic->requiredLocalX)
        return CL_RESULT(info.value(std::array<size_t, 3>{0,0,0}));
    if (key == CL_KERNEL_COMPILE_WORK_GROUP_SIZE)
        return CL_RESULT(info.value(std::array<size_t, 3>{size_t(local[0]), size_t(local[1]), size_t(local[2])}));
    if (key != CL_KERNEL_WORK_GROUP_SIZE) return CL_RESULT(CL_INVALID_VALUE);
    return CL_RESULT(info.value<size_t>(local[0] * local[1] * local[2]));
}

#define LIFETIME(Name, Type, Error)                                       \
    cl_int clRetain##Name(Type h) {                                       \
        CL_CALL({"handle", traceId(h)});                                  \
        return CL_RESULT(invoke([&] { return retain(h, Error); }));        \
    }                                                                     \
    cl_int clRelease##Name(Type h) {                                      \
        CL_CALL({"handle", traceId(h)});                                  \
        return CL_RESULT(invoke([&] { return release(h, Error); }));       \
    }
LIFETIME(Context, cl_context, CL_INVALID_CONTEXT)
LIFETIME(CommandQueue, cl_command_queue, CL_INVALID_COMMAND_QUEUE)
LIFETIME(MemObject, cl_mem, CL_INVALID_MEM_OBJECT)
LIFETIME(Program, cl_program, CL_INVALID_PROGRAM)
LIFETIME(Kernel, cl_kernel, CL_INVALID_KERNEL)
cl_int clRetainEvent(cl_event e) {
    CL_CALL();
    return CL_RESULT(invoke([&] { return retain(e, CL_INVALID_EVENT); }));
}
cl_int clReleaseEvent(cl_event e) {
    CL_CALL();
    return CL_RESULT(invoke([&] {
        // One owner. Refuse to strand dependants without a signaller.
        auto v=lookup(e);
        if (v && v->host && v->references==1 && v->phase>CL_COMPLETE && v.use_count()>2)
            return CL_INVALID_OPERATION;
        return release(e, CL_INVALID_EVENT);
    }));
}
cl_event clCreateUserEvent(cl_context ctx, cl_int* err) {
    CL_CALL();
    return create<_cl_event>(err,[&](_cl_event& e) {
        e.host=lookup(ctx);
        if (!e.host) return CL_INVALID_CONTEXT;
        e.type=CL_COMMAND_USER;
        e.phase=CL_SUBMITTED;
        return CL_SUCCESS;
    });
}
cl_int clSetUserEventStatus(cl_event event, cl_int state) {
    CL_CALL();
    return CL_RESULT(invoke([&]() -> cl_int {
        auto e=lookup(event);
        if (!e || !e->host) return CL_INVALID_EVENT;
        if (state>CL_COMPLETE) return CL_INVALID_VALUE;
        if (e->phase<=CL_COMPLETE) return CL_INVALID_OPERATION;
        e->phase=state;
        if (!poster) progress(true);
        return CL_SUCCESS;
    }));
}
#undef LIFETIME
}

namespace {
// All accepted dependencies already precede this command on the same physical
// FIFO. Validation or device failures invalidate the entire pending suffix.
cl_int dependencies(const _cl_command_queue& q, cl_uint n, const cl_event* list, cl_event* out, bool* defer=nullptr, bool blocking=false) {
    if (bool(n) != bool(list)) return CL_INVALID_EVENT_WAIT_LIST;
    bool blocked=holding(q);
    for (cl_uint i = 0; i < n; ++i) {
        auto e = lookup(list[i]);
        if (!e || out == list + i) return CL_INVALID_EVENT_WAIT_LIST;
        if (q.context != contextOf(e)) return CL_INVALID_CONTEXT;
        CL_TRACE(trace::emit("ASYNC", "dependency", "wait-list", trace::correlation(), e->ticket ? gpu::serialOf(e->ticket) : 0,
                             {{"event", e->id}}, 2));
        const auto code=observed(e);
        if (code < CL_COMPLETE) return CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST;
        blocked |= code>CL_COMPLETE && (!e->ticket || e->hostBlocked);
    }
    if (blocked && blocking) {
        // Snapshot before progress can retire nodes or suspend the owner.
        // Only drive submitted ancestors. Never wait on our own signaller.
        std::vector<Signal> orders;
        if (auto tail=q.held.lock()) orders.push_back(tail);
        for (cl_uint i=0;i<n;++i) orders.push_back(lookup(list[i]));
        progress(false);
        for (const auto& e:orders) if (needsOwner(e)) return CL_INVALID_OPERATION;
        for (const auto& e:orders) if (auto error=drive(e)) return error;
        blocked=false;
    }
    if (blocked && !defer) return CL_INVALID_OPERATION;
    if (defer) *defer=blocked;
    return gpu::available() ? CL_SUCCESS : CL_DEVICE_NOT_AVAILABLE;
}
template <class Submit>
cl_int enqueue(std::shared_ptr<_cl_command_queue> q, cl_event* out, cl_command_type type, bool blocking,
               Submit submit) {
    // Reserve the handle before submission. It belongs to the application
    // only after a successful blocking wait (or successful async submit).
    auto discard = [](cl_event e) { release(e, CL_INVALID_EVENT); };
    std::unique_ptr<_cl_event, decltype(discard)> event(nullptr, discard);
    if (out) {
        auto e = std::make_shared<_cl_event>();
        e->queue = q;
        e->type = type;
        event.reset(publish(std::move(e)));
    }
    try {
        q->tail = submit();
        if (!q->tail || gpu::status(q->tail) == EventState::failed) return CL_OUT_OF_RESOURCES;
        if (blocking && !gpu::wait(q->tail)) {
            gpu::abortSubmission();
            return CL_OUT_OF_RESOURCES;
        }
    } catch (...) {
        gpu::abortSubmission();
        throw;
    }
    if (event) {
        event->ticket = q->tail;
        CL_TRACE(trace::emit("ASYNC", "event", "attach", trace::correlation(), gpu::serialOf(q->tail),
                             {{"event", event->id}, {"queue", q->id}, {"type", type}}));
        *out = event.release();
    }
    return CL_SUCCESS;
}
enum class Join { waitList, marker, barrier, wait };
cl_int checkpoint(cl_command_queue queue, cl_command_type type, cl_uint n,
                  const cl_event* list, cl_event* out, Join form=Join::waitList) {
    return invoke([&]() -> cl_int {
        auto q=lookup(queue);
        if (!q) return CL_INVALID_COMMAND_QUEUE;
        // The original 1.0 functions have different null and count rules.
        if (form==Join::marker && !out) return CL_INVALID_VALUE;
        if (form==Join::wait && (!n || !list)) return CL_INVALID_VALUE;
        bool defer=false;
        if (auto err=dependencies(*q,n,list,out,&defer)) {
            if (form==Join::wait && err==CL_INVALID_EVENT_WAIT_LIST) return CL_INVALID_EVENT;
            if (form!=Join::waitList && (err==CL_DEVICE_NOT_AVAILABLE ||
                err==CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST)) return CL_OUT_OF_RESOURCES;
            return err;
        }
        if (defer) return reserve(q,out,type,n,list,{},[]{return gpu::checkpoint();});
        return enqueue(q,out,type,false,[]{return gpu::checkpoint();});
    });
}

cl_int rectangle(cl_command_type type, cl_command_queue queue, cl_mem source, cl_mem dest,
                 cl_bool blocking, const size_t* from, const size_t* to, const size_t* region,
                 size_t sr, size_t ss, size_t dr, size_t ds, const void* input, void* output,
                 cl_uint count, const cl_event* list, cl_event* out) {
    return invoke([&]() -> cl_int {
        auto q=lookup(queue);
        if (!q) return CL_INVALID_COMMAND_QUEUE;
        auto a=lookup(source), b=lookup(dest);
        const bool read=type==CL_COMMAND_READ_BUFFER_RECT, write=type==CL_COMMAND_WRITE_BUFFER_RECT;
        if ((!write&&!a)||(!read&&!b)) return CL_INVALID_MEM_OBJECT;
        if ((a&&a->context!=q->context)||(b&&b->context!=q->context)) return CL_INVALID_CONTEXT;
        if (blocking>CL_TRUE||(read&&!output)||(write&&!input)) return CL_INVALID_VALUE;
        if ((read && !a->permitsHost(false)) || (write && !b->permitsHost(true))) return CL_INVALID_OPERATION;
        // Bound pointer arithmetic separately. The caller owns host capacity.
        auto hostLimit=[](const void* p){return UINTPTR_MAX-reinterpret_cast<uintptr_t>(p);};
        auto src=plan_rect(a?a->size:hostLimit(input),from,region,sr,ss);
        auto dst=plan_rect(b?b->size:hostLimit(output),to,region,dr,ds);
        if (!src||!dst||(a&&!src->aligned())||(b&&!dst->aligned())) return CL_INVALID_VALUE;
        if (a) src->offset += a->offset;
        if (b) dst->offset += b->offset;
        if ((a && a->mapped(*src,false)) || (b && b->mapped(*dst,true))) return CL_INVALID_OPERATION;
        if (a && b && a->buffer==b->buffer) {
            if (src->pitch!=dst->pitch||src->slice!=dst->slice) return CL_INVALID_VALUE;
            if (intersects(*src,*dst)) return CL_MEM_COPY_OVERLAP;
        }
        if (!blocking && ((read && MapBytes::overlaps(output,*dst)) ||
                          (write && MapBytes::overlaps(input,*src)))) return CL_INVALID_OPERATION;
        if (auto err=dependencies(*q,count,list,out,nullptr,blocking)) return err;
        return enqueue(q,out,type,blocking,[&]{
            if (b) b->invalidate();
            return gpu::rectangular(a?a->buffer:nullptr,b?b->buffer:nullptr,*src,*dst,input,output);
        });
    });
}

cl_int transfer(cl_command_queue queue, cl_mem handle, cl_bool blocking, size_t offset, size_t n, void* dst,
                const void* src, cl_uint count, const cl_event* list, cl_event* out) {
    return invoke([&]() -> cl_int {
        auto q = lookup(queue);
        if (!q) return CL_INVALID_COMMAND_QUEUE;
        auto b = lookup(handle);
        if (!b) return CL_INVALID_MEM_OBJECT;
        if (q->context != b->context) return CL_INVALID_CONTEXT;
        auto plan = plan_transfer(b->size, b->size, offset, n);
        if ((!src && !dst) || blocking > CL_TRUE || !plan || !plan->direct) return CL_INVALID_VALUE;
        if (b->mapped(offset+b->offset,n,src!=nullptr)) return CL_INVALID_OPERATION;
        if (!b->permitsHost(src != nullptr)) return CL_INVALID_OPERATION;
        bool defer=false;
        // A raw host pointer cannot borrow a map across asynchronous
        // delivery. A later unmap may fail independently or snapshot early.
        const auto base=reinterpret_cast<uintptr_t>(src ? src : dst);
        if (n>UINTPTR_MAX-base) return CL_INVALID_VALUE;
        if (!blocking && MapBytes::overlaps(base,n)) return CL_INVALID_OPERATION;
        if (auto error = dependencies(*q, count, list, out, &defer,blocking)) return error;
        if (defer) {
            if (blocking) return CL_INVALID_OPERATION;
            offset+=b->offset;
            if (!src) return reserve(q,out,CL_COMMAND_READ_BUFFER,count,list,{},
                [b,offset,n,dst]{ return gpu::read(b->buffer,offset,n,dst); },b);
            // CL_FALSE writes require the caller to keep source bytes stable
            // until completion. Keep that rule and the original pointer.
            return reserve(q,out,CL_COMMAND_WRITE_BUFFER,count,list,b,
                [b,offset,n,src]{ return gpu::write(b->buffer,offset,n,src); });
        }
        return enqueue(q, out, src ? CL_COMMAND_WRITE_BUFFER : CL_COMMAND_READ_BUFFER, blocking, [&] {
            if (src) b->invalidate();
            offset += b->offset;
            return src ? gpu::write(b->buffer, offset, n, src) : gpu::read(b->buffer, offset, n, dst);
        });
    });
}
} // namespace
extern "C" {
cl_int clEnqueueMarker(cl_command_queue q, cl_event* out) {
    CL_CALL({"q",traceId(q)});
    return CL_RESULT(checkpoint(q,CL_COMMAND_MARKER,0,nullptr,out,Join::marker));
}
cl_int clEnqueueBarrier(cl_command_queue q) {
    CL_CALL({"q",traceId(q)});
    return CL_RESULT(checkpoint(q,CL_COMMAND_BARRIER,0,nullptr,nullptr,Join::barrier));
}
cl_int clEnqueueWaitForEvents(cl_command_queue q, cl_uint n, const cl_event* list) {
    CL_CALL({"q",traceId(q)},{"n",n});
    // No output event and no synchronous host wait. The new tail covers
    // preceding tickets, including read completion on another logical queue.
    return CL_RESULT(checkpoint(q,CL_COMMAND_BARRIER,n,list,nullptr,Join::wait));
}
cl_int clEnqueueMarkerWithWaitList(cl_command_queue q, cl_uint n, const cl_event* list, cl_event* out) {
    CL_CALL({"q",traceId(q)},{"n",n});
    return CL_RESULT(checkpoint(q,CL_COMMAND_MARKER,n,list,out));
}
cl_int clEnqueueBarrierWithWaitList(cl_command_queue q, cl_uint n, const cl_event* list, cl_event* out) {
    CL_CALL({"q",traceId(q)},{"n",n});
    return CL_RESULT(checkpoint(q,CL_COMMAND_BARRIER,n,list,out));
}
// All accepted buffers already live on this context's single WebGPU device.
// No host mirror is made. A queue fence owns every view through completion.
cl_int clEnqueueMigrateMemObjects(cl_command_queue queue, cl_uint count, const cl_mem* objects,
                                  cl_mem_migration_flags flags, cl_uint n,
                                  const cl_event* list, cl_event* out) {
    CL_CALL({"q",traceId(queue)},{"count",count},{"flags",flags},{"n",n});
    return CL_RESULT(invoke([&]() -> cl_int {
        auto q=lookup(queue);
        if (!q) return CL_INVALID_COMMAND_QUEUE;
        constexpr cl_mem_migration_flags known=CL_MIGRATE_MEM_OBJECT_HOST|CL_MIGRATE_MEM_OBJECT_CONTENT_UNDEFINED;
        if (!count || !objects || (flags & ~known)) return CL_INVALID_VALUE;
        if (flags) return CL_INVALID_OPERATION; // host and discard outside this contract
        std::vector<gpu::Binding> resident;
        for (cl_uint i=0;i<count;++i) {
            auto mem=lookup(objects[i]);
            if (!mem) return CL_INVALID_MEM_OBJECT;
            if (q->context!=mem->context) return CL_INVALID_CONTEXT;
            if (mem->mapped(mem->offset,mem->size,true)) return CL_INVALID_OPERATION;
            resident.push_back({i,mem->buffer,mem->offset,mem->size});
        }
        if (auto err=dependencies(*q,n,list,out)) return err;
        return enqueue(q,out,CL_COMMAND_MIGRATE_MEM_OBJECTS,false,[&]{
            return gpu::checkpoint(std::move(resident));
        });
    }));
}
cl_int clEnqueueReadBufferRect(cl_command_queue q, cl_mem b, cl_bool blocking, const size_t* buffer,
                               const size_t* host, const size_t* region, size_t br, size_t bs,
                               size_t hr, size_t hs, void* output, cl_uint count,
                               const cl_event* list, cl_event* out) {
    CL_CALL({"q",traceId(q)},{"b",traceId(b)},{"count",count});
    return CL_RESULT(rectangle(CL_COMMAND_READ_BUFFER_RECT,q,b,nullptr,blocking,buffer,host,region,
                               br,bs,hr,hs,nullptr,output,count,list,out));
}
cl_int clEnqueueWriteBufferRect(cl_command_queue q, cl_mem b, cl_bool blocking, const size_t* buffer,
                                const size_t* host, const size_t* region, size_t br, size_t bs,
                                size_t hr, size_t hs, const void* input, cl_uint count,
                                const cl_event* list, cl_event* out) {
    CL_CALL({"q",traceId(q)},{"b",traceId(b)},{"count",count});
    return CL_RESULT(rectangle(CL_COMMAND_WRITE_BUFFER_RECT,q,nullptr,b,blocking,host,buffer,region,
                               hr,hs,br,bs,input,nullptr,count,list,out));
}
cl_int clEnqueueCopyBufferRect(cl_command_queue q, cl_mem a, cl_mem b, const size_t* from,
                               const size_t* to, const size_t* region, size_t sr, size_t ss,
                               size_t dr, size_t ds, cl_uint count, const cl_event* list, cl_event* out) {
    CL_CALL({"q",traceId(q)},{"src",traceId(a)},{"dst",traceId(b)},{"count",count});
    return CL_RESULT(rectangle(CL_COMMAND_COPY_BUFFER_RECT,q,a,b,CL_FALSE,from,to,region,
                               sr,ss,dr,ds,nullptr,nullptr,count,list,out));
}
cl_int clEnqueueWriteBuffer(cl_command_queue q, cl_mem b, cl_bool blocking, size_t offset, size_t n,
                            const void* src, cl_uint count, const cl_event* list, cl_event* out) {
    CL_CALL({"q", traceId(q)}, {"b", traceId(b)}, {"blocking", blocking}, {"offset", offset}, {"n", n}, {"count", count});
    return CL_RESULT(transfer(q, b, blocking, offset, n, nullptr, src, count, list, out));
}
cl_int clEnqueueReadBuffer(cl_command_queue q, cl_mem b, cl_bool blocking, size_t offset, size_t n, void* dst,
                           cl_uint count, const cl_event* list, cl_event* out) {
    CL_CALL({"q", traceId(q)}, {"b", traceId(b)}, {"blocking", blocking}, {"offset", offset}, {"n", n}, {"count", count});
    return CL_RESULT(transfer(q, b, blocking, offset, n, dst, nullptr, count, list, out));
}
cl_int clEnqueueCopyBuffer(cl_command_queue queue, cl_mem source, cl_mem destination,
                           size_t from, size_t to, size_t n, cl_uint count,
                           const cl_event* list, cl_event* out) {
    CL_CALL({"q", traceId(queue)}, {"src", traceId(source)}, {"dst", traceId(destination)},
            {"from", from}, {"to", to}, {"n", n}, {"count", count});
    return CL_RESULT(invoke([&]() -> cl_int {
        auto q = lookup(queue);
        if (!q) return CL_INVALID_COMMAND_QUEUE;
        auto src = lookup(source), dst = lookup(destination);
        if (!src || !dst) return CL_INVALID_MEM_OBJECT;
        if (src->context != q->context || dst->context != q->context) return CL_INVALID_CONTEXT;
        if (!plan_transfer(src->size, src->size, from, n) ||
            !plan_transfer(dst->size, dst->size, to, n)) return CL_INVALID_VALUE;
        from += src->offset;
        to += dst->offset;
        if (src->mapped(from,n,false) || dst->mapped(to,n,true)) return CL_INVALID_OPERATION;
        if (src->buffer == dst->buffer && (from < to ? to-from : from-to) < n) return CL_MEM_COPY_OVERLAP;
        bool defer=false;
        if (auto err=dependencies(*q,count,list,out,&defer)) return err;
        if (defer) return reserve(q,out,CL_COMMAND_COPY_BUFFER,count,list,dst,
            [src,dst,from,to,n]{ return gpu::moveBytes(src->buffer,dst->buffer,from,to,n); },src);
        return enqueue(q, out, CL_COMMAND_COPY_BUFFER, false, [&] {
            // A device error can leave the outcome unknown. Never restore
            // an observation after entering the mutation path.
            dst->invalidate();
            return gpu::moveBytes(src->buffer, dst->buffer, from, to, n);
        });
    }));
}
cl_int clEnqueueFillBuffer(cl_command_queue queue, cl_mem handle, const void* pattern,
                           size_t width, size_t offset, size_t n, cl_uint count,
                           const cl_event* list, cl_event* out) {
    CL_CALL({"q", traceId(queue)}, {"b", traceId(handle)}, {"patternBytes", width},
            {"offset", offset}, {"n", n}, {"count", count});
    return CL_RESULT(invoke([&]() -> cl_int {
        auto q = lookup(queue);
        if (!q) return CL_INVALID_COMMAND_QUEUE;
        auto dst = lookup(handle);
        if (!dst) return CL_INVALID_MEM_OBJECT;
        if (dst->context != q->context) return CL_INVALID_CONTEXT;
        if (!pattern || !width || width > 128 || (width & (width-1)) ||
            offset % width || n % width || !plan_transfer(dst->size, dst->size, offset, n))
            return CL_INVALID_VALUE;
        bool defer=false;
        if (auto err=dependencies(*q,count,list,out,&defer)) return err;
        if (dst->mapped(offset+dst->offset,n,true)) return CL_INVALID_OPERATION;
        if (defer) {
            std::array<std::byte,128> snapshot{};
            std::memcpy(snapshot.data(),pattern,width);
            offset+=dst->offset;
            return reserve(q,out,CL_COMMAND_FILL_BUFFER,count,list,dst,
                [dst,offset,n,snapshot,width]{
                    return gpu::moveBytes({},dst->buffer,0,offset,n,{snapshot.data(),width});
                });
        }
        return enqueue(q, out, CL_COMMAND_FILL_BUFFER, false, [&] {
            dst->invalidate();
            return gpu::moveBytes({}, dst->buffer, 0, dst->offset + offset, n,
                                  {static_cast<const std::byte*>(pattern), width});
        });
    }));
}
void* clEnqueueMapBuffer(cl_command_queue queue, cl_mem handle, cl_bool blocking, cl_map_flags flags,
                         size_t offset, size_t n, cl_uint count, const cl_event* list, cl_event* out,
                         cl_int* error) {
    CL_CALL({"queue",traceId(queue)},{"buffer",traceId(handle)},{"flags",flags},
            {"offset",offset},{"size",n},{"blocking",blocking});
    void* result = nullptr;
    const cl_int code = invoke([&]() -> cl_int {
        auto q = lookup(queue);
        if (!q) return CL_INVALID_COMMAND_QUEUE;
        auto b = lookup(handle);
        if (!b || !b->references) return CL_INVALID_MEM_OBJECT;
        if (b->context != q->context) return CL_INVALID_CONTEXT;
        constexpr cl_map_flags valid = CL_MAP_READ | CL_MAP_WRITE | CL_MAP_WRITE_INVALIDATE_REGION;
        const bool invalidate = flags == CL_MAP_WRITE_INVALIDATE_REGION;
        const bool write = invalidate || (flags & CL_MAP_WRITE);
        auto range = plan_transfer(b->size,b->size,offset,n);
        if (!range || blocking > CL_TRUE || !flags || (flags & ~valid) ||
            (!invalidate && (flags & CL_MAP_WRITE_INVALIDATE_REGION))) return CL_INVALID_VALUE;
        if (!range->direct || (write && !b->permitsHost(true)) ||
            ((flags & CL_MAP_READ) && !b->permitsHost(false))) return CL_INVALID_OPERATION;
        progress(false);
        bool defer=false;
        if (auto err = dependencies(*q,count,list,out,&defer,blocking)) return err;
        if ((defer && blocking) || conflicts(*q,*b,write,count,list)) return CL_INVALID_OPERATION;
        offset += b->offset;
        if (b->mapped(offset,n,write)) return CL_INVALID_OPERATION;
        if (b->windows().size() >= UINT32_MAX) return CL_OUT_OF_RESOURCES;
        // Reserve every potentially throwing allocation before a caller
        // can acquire either the event or its associated map pointer.
        auto bytes = std::make_shared<MapBytes>(b->buffer,n);
        gpu::Storage storage(bytes,b->buffer.get());
        std::list<Window> reservation;
        reservation.push_back({handle,offset,n,write,bytes,{}});
        std::vector<gpu::Binding> keep;
        if (invalidate) keep.push_back({0,storage,offset,n});
        if (defer) {
            result=bytes->aligned;
            return reserve(q,out,CL_COMMAND_MAP_BUFFER,count,list,write?b:nullptr,
                [storage,bytes,offset,n,invalidate,keep=std::move(keep)]() mutable {
                    if (invalidate) return gpu::checkpoint(std::move(keep));
                    return gpu::read(storage,offset,n,bytes->aligned);
                },{},b,&reservation.front(),&reservation);
        }
        const cl_int err = enqueue(q,out,CL_COMMAND_MAP_BUFFER,blocking,[&] {
            if (write) b->invalidate();
            if (invalidate) return gpu::checkpoint(std::move(keep));
            return gpu::read(storage,offset,n,bytes->aligned);
        });
        if (err != CL_SUCCESS) return err;
        reservation.front().ready = q->tail;
        auto& all = b->windows();
        all.splice(all.end(),reservation);
        result = bytes->aligned;
        return CL_SUCCESS;
    });
    if (error) *error = code;
    CL_TRACE(traceCall.result(code));
    return code == CL_SUCCESS ? result : nullptr;
}
cl_int clEnqueueUnmapMemObject(cl_command_queue queue, cl_mem handle, void* pointer, cl_uint count,
                               const cl_event* list, cl_event* out) {
    CL_CALL({"queue",traceId(queue)},{"buffer",traceId(handle)},{"count",count});
    return CL_RESULT(invoke([&]() -> cl_int {
        auto q = lookup(queue);
        if (!q) return CL_INVALID_COMMAND_QUEUE;
        auto b = lookup(handle);
        if (!b || !b->references) return CL_INVALID_MEM_OBJECT;
        if (b->context != q->context) return CL_INVALID_CONTEXT;
        progress(false);
        auto& all = b->windows();
        const auto it = std::find_if(all.begin(),all.end(),[&](const Window& w) {
            return w.view == handle && w.bytes->aligned == pointer;
        });
        if (it == all.end() || it->unmapping) return CL_INVALID_VALUE;
        bool defer=false;
        if (auto err = dependencies(*q,count,list,out,&defer)) return err;
        if (it->gate) return CL_INVALID_OPERATION;
        const auto state = gpu::status(it->ready);
        if (state == EventState::failed) return CL_OUT_OF_RESOURCES;
        gpu::Storage storage(it->bytes,b->buffer.get());
        const bool fence = !it->writes || state != EventState::complete;
        std::vector<gpu::Binding> keep;
        if (fence) keep.push_back({0,storage,it->begin,it->size});
        if (defer) {
            return reserve(q,out,CL_COMMAND_UNMAP_MEM_OBJECT,count,list,it->writes?b:nullptr,
                [storage,lease=it->bytes,begin=it->begin,n=it->size,fence,keep=std::move(keep)]() mutable {
                    if (fence) return gpu::checkpoint(std::move(keep));
                    return gpu::write(storage,begin,n,lease->aligned);
                },{},b,&*it);
        }
        const cl_int err = enqueue(q,out,CL_COMMAND_UNMAP_MEM_OBJECT,false,[&] {
            // Before completion a nonblocking pointer cannot have any
            // legitimate host edits. Do not overwrite the pending read with
            // staging zeros. The ordered fence retains both allocations.
            if (fence) return gpu::checkpoint(std::move(keep));
            b->invalidate();
            return gpu::write(storage,it->begin,it->size,pointer);
        });
        if (err == CL_SUCCESS) all.erase(it);
        return err;
    }));
}
// End private mapping experiment.
// Task commands use the same validated launch and submission path. Keep
// their distinct event type even after the application releases the kernel.
static cl_int enqueueRange(cl_command_queue queue, cl_kernel handle, cl_uint dims, const size_t* offset,
                           const size_t* global, const size_t* local, cl_uint count, const cl_event* list,
                           cl_event* out, cl_command_type type) {
    return invoke([&]() -> cl_int {
        auto q = lookup(queue);
        if (!q) return CL_INVALID_COMMAND_QUEUE;
        auto k = lookup(handle);
        if (!k) return CL_INVALID_KERNEL;
        if (q->context != k->program->context) return CL_INVALID_CONTEXT;
        const auto& entry = *k->entry;
        if (dims != entry.dimensions) return CL_INVALID_WORK_DIMENSION;
        if (!global) return CL_INVALID_GLOBAL_WORK_SIZE;
        Size extent{1, 1, 1};
        Size selected = entry.local;
        size_t pipelineIndex = k->entryIndex;
        for (unsigned i = 0; i < dims; ++i) {
            if (offset && offset[i]) return CL_INVALID_GLOBAL_OFFSET;
            if (!global[i]) return CL_INVALID_GLOBAL_WORK_SIZE;
            if (!entry.automatic && ((local && local[i] != selected[i]) || global[i] % selected[i]))
                return CL_INVALID_WORK_GROUP_SIZE;
            extent[i] = global[i];
        }
        if (entry.automatic) {
            const auto& variants = k->program->compiled;
            size_t index = variants.size();
            while (index > 0) {
                selected = variants[--index];
                if ((!local || *local == selected[0]) && extent[0] % selected[0] == 0) break;
            }
            if ((local && *local != selected[0]) || extent[0] % selected[0])
                return CL_INVALID_WORK_GROUP_SIZE;
            pipelineIndex += index * k->program->entries.size();
        }
        auto groups = dispatch(dims, extent, selected, {}, gpu::capabilities().dispatch);
        if (!groups) return CL_INVALID_GLOBAL_WORK_SIZE;
        if (auto error = dependencies(*q, count, list, out)) return error;
        if (std::find(k->set.begin(), k->set.end(), false) != k->set.end()) return CL_INVALID_KERNEL_ARGS;
        const auto pod = k->layout->block.snapshot();
        std::optional<uint64_t> bytes;
        std::optional<std::vector<size_t>> counts;
        if (!entry.automatic) {
            counts = requiredElements(entry, extent, pod);
            if (!counts) return CL_INVALID_GLOBAL_WORK_SIZE;
        }
        std::vector<gpu::Binding> bindings;
        for (const auto& arg : k->entry->args) {
            if (arg.kind != Kind::storage) continue;
            auto b = k->buffers[arg.ordinal].lock();
            if (!b) return CL_INVALID_MEM_OBJECT;
            if ((arg.access == Access::read && (b->flags & CL_MEM_WRITE_ONLY)) ||
                (arg.access == Access::write && (b->flags & CL_MEM_READ_ONLY)) ||
                (arg.access == Access::read_write && (b->flags & (CL_MEM_READ_ONLY | CL_MEM_WRITE_ONLY))))
                return CL_INVALID_OPERATION;
            if (entry.automatic) {
                const auto& rule = *entry.automatic;
                if (rule.recordBytes && arg.access == Access::read) bytes = rule.recordBytes;
                else if (rule.recordSlots && !arg.ordinal) bytes = uint64_t(rule.recordSlots) * 16;
                else bytes = requiredBytes(rule.capacity, extent, arg.alignment);
                if (!bytes || *bytes > gpu::capabilities().maxAllocation) return CL_INVALID_GLOBAL_WORK_SIZE;
            }
            if (bytes ? *bytes > b->size : (*counts)[arg.ordinal] > b->size / sizeof(float))
                return CL_INVALID_GLOBAL_WORK_SIZE;
            if (b->mapped(b->offset,b->size,arg.access!=Access::read)) return CL_INVALID_OPERATION;
            for (auto& prior : bindings)
                if (prior.storage == b->buffer) return CL_INVALID_OPERATION;
            // Fail closed even if validation of a later argument or launch
            // fails. Reads of a formerly observed buffer do not invalidate it.
            if (arg.access != Access::read) b->invalidate();
            bindings.push_back({arg.binding, b->buffer, b->offset, b->size});
        }
        return enqueue(q, out, type, false, [&] {
            return gpu::launch(k->program->pipelines[pipelineIndex], std::move(bindings), k->layout->binding, pod, *groups,
                               !out && !count ? q.get() : nullptr);
        });
    });
}
cl_int clEnqueueNDRangeKernel(cl_command_queue queue, cl_kernel handle, cl_uint dims, const size_t* offset,
                              const size_t* global, const size_t* local, cl_uint count, const cl_event* list,
                              cl_event* out) {
    CL_CALL({"queue", traceId(queue)}, {"handle", traceId(handle)}, {"dims", dims}, {"count", count});
    return CL_RESULT(enqueueRange(queue, handle, dims, offset, global, local, count, list, out,
                                  CL_COMMAND_NDRANGE_KERNEL));
}
cl_int clEnqueueTask(cl_command_queue queue, cl_kernel handle, cl_uint count, const cl_event* list, cl_event* out) {
    CL_CALL({"queue", traceId(queue)}, {"handle", traceId(handle)}, {"count", count});
    constexpr size_t one = 1;
    return CL_RESULT(enqueueRange(queue, handle, 1, nullptr, &one, &one, count, list, out, CL_COMMAND_TASK));
}
cl_int clFlush(cl_command_queue queue) {
    CL_CALL({"queue", traceId(queue)});
    if (!lookup(queue)) return CL_RESULT(CL_INVALID_COMMAND_QUEUE);
    if (!pending.empty()) {
        auto result=invoke([] { progress(true); return CL_SUCCESS; });
        if (result) return CL_RESULT(result);
    }
#ifdef CLWEBGPU_BATCH
    return CL_RESULT(invoke([] { return gpu::flush() ? CL_SUCCESS : CL_OUT_OF_RESOURCES; }));
#else
    return CL_RESULT(gpu::available() ? CL_SUCCESS : CL_OUT_OF_RESOURCES);
#endif
}
cl_int clFinish(cl_command_queue queue) {
    CL_CALL({"queue", traceId(queue)});
    return CL_RESULT(invoke([&] {
        auto q = lookup(queue);
        if (!q) return CL_INVALID_COMMAND_QUEUE;
        if (auto e = q->held.lock()) {
            auto result=drive(e);
            if (result==CL_INVALID_OPERATION) return CL_INVALID_OPERATION;
            if (result && !q->rejected) return CL_OUT_OF_RESOURCES;
        }
        const bool ok=gpu::wait(q->tail) && gpu::available();
        return ok && !std::exchange(q->rejected,false) ? CL_SUCCESS : CL_OUT_OF_RESOURCES;
    }));
}
cl_int clWaitForEvents(cl_uint n, const cl_event* list) {
    CL_CALL({"n", n});
    return CL_RESULT(invoke([&] {
        if (!n || !list) return CL_INVALID_VALUE;
        // Snapshot every ticket before the first Asyncify suspension. The
        // caller's list is borrowed and can change while the browser runs.
        std::vector<Signal> events;
        cl_context context = nullptr;
        for (cl_uint i = 0; i < n; ++i) {
            auto e = lookup(list[i]);
            if (!e) return CL_INVALID_EVENT;
            if (!i) context = contextOf(e).get();
            if (contextOf(e).get() != context) return CL_INVALID_CONTEXT;
            events.push_back(std::move(e));
        }
        progress(false);
        for (const auto& e:events) if (needsOwner(e)) return CL_INVALID_OPERATION;
        bool ok = true;
        for (const auto& e:events) {
            if (e->ticket && !e->reservedOrder) {
                if (!gpu::wait(e->ticket)) ok=false;
            } else if (drive(e)) ok=false;
        }
        return ok ? CL_SUCCESS : CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST;
    }));
}
cl_int clSetEventCallback(cl_event handle, cl_int when,
                          void (CL_CALLBACK *callback)(cl_event, cl_int, void*), void* data) {
    CL_CALL({"handle", traceId(handle)}, {"when", when});
    return CL_RESULT(invoke([&] {
        auto event = lookup(handle);
        if (!event) return CL_INVALID_EVENT;
        if (!callback || (when != CL_COMPLETE && when != CL_RUNNING && when != CL_SUBMITTED))
            return CL_INVALID_VALUE;
        notifications.push_back({std::move(event), when, callback, data});
        return CL_SUCCESS;
    }));
}
cl_int clGetEventInfo(cl_event handle, cl_event_info key, size_t n, void* out, size_t* actual) {
    CL_CALL({"handle", traceId(handle)}, {"key", key}, {"n", n});
    auto e = lookup(handle);
    if (!e) return CL_RESULT(CL_INVALID_EVENT);
    Info info{n, out, actual};
    switch (key) {
    case CL_EVENT_COMMAND_QUEUE:
        return CL_RESULT(info.value(e->queue.get()));
    case CL_EVENT_CONTEXT:
        return CL_RESULT(info.value(contextOf(e).get()));
    case CL_EVENT_COMMAND_TYPE:
        return CL_RESULT(info.value(e->type));
    case CL_EVENT_REFERENCE_COUNT:
        return CL_RESULT(info.value<cl_uint>(e->references));
    case CL_EVENT_COMMAND_EXECUTION_STATUS: {
        return CL_RESULT(info.value<cl_int>(observed(e)));
    }
    default:
        return CL_RESULT(CL_INVALID_VALUE);
    }
}
cl_int clGetEventProfilingInfo(cl_event e, cl_profiling_info, size_t, void*, size_t*) {
    CL_CALL({"e", traceId(e)});
    return CL_RESULT(lookup(e) ? CL_PROFILING_INFO_NOT_AVAILABLE : CL_INVALID_EVENT);
}
}
