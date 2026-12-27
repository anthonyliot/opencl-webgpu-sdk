#include "backend.hpp"
#ifndef CLWEBGPU_PORT_ARCHIVE
#include "byte-transfer.hpp"
#endif
#include "trace.hpp"
#include "completion.hpp"
#include "read-slot.hpp"
#include <algorithm>
#include <cstring>
#include <deque>
#include <emscripten.h>
#include <webgpu/webgpu_cpp.h>

namespace clwebgpu::gpu {
using namespace wgpu;
#ifdef CLWEBGPU_TRACE
// Move-only labels follow the wrapper without owning a WebGPU resource.
struct Label {
    unsigned id = 0;
    const char* kind = nullptr;
    Label() = default;
    Label(Label&& other) noexcept : id(std::exchange(other.id,0)), kind(other.kind) {}
    void open(const char* type, size_t bytes = 0, uint64_t cmd = 0) {
        kind = type;
        id = ++trace::objects;
        trace::emit("WEBGPU", "create", kind, trace::correlation(), cmd, {{"id",id},{"bytes",bytes}});
    }
    void close() {
        if (id) CL_LOG(WEBGPU, "release", kind, {"id",id});
        id = 0;
    }
    ~Label() { close(); }
};
uint64_t waitingCommand = 0;
#endif
struct Buffer {
    wgpu::Buffer value;
    size_t size;
#ifdef CLWEBGPU_TRACE
    Label label{};
#endif
};
struct Pipeline {
    ComputePipeline value;
#ifdef CLWEBGPU_TRACE
    Label label;
#endif
};
struct Command : Completion {
    uint64_t serial;
#ifdef CLWEBGPU_TRACE
    unsigned origin = trace::correlation();
    Label temporary;
#endif
    bool validated = false, done = false;
    std::vector<Binding> resources;
    Executable executable;
    wgpu::Buffer uniform, staging, scratch;
    // Only an unsuccessful command can still own staging here. A pending
    // map holds the command until its callback revokes or retires the map.
    void discardStaging() {
        auto handle = std::exchange(staging, nullptr);
        if (handle) handle.Destroy();
    }
    ~Command() { discardStaging(); }
};

namespace {
Instance instance;
Device device;
// Zero is the explicit retirement policy. A private qualification build
// can substitute a bounded exact-size idle slot. Never pool application data.
constexpr size_t idleReadLimit = 0;
ReadSlot<wgpu::Buffer, idleReadLimit> readSlot;
ComputePipeline byteTransfer;
Capabilities caps;
bool failed = false, closing = false, destroyed = false, suspended = false;
std::deque<Ticket> pending;
#ifdef CLWEBGPU_BATCH
// A queue pointer is an identity token only. Release flushes before reuse.
// Each submission contains separately encoded, ordered compute passes.
struct Batch {
    const void* owner;
    std::vector<Ticket> members;
    std::vector<CommandBuffer> buffers;
    bool accepted = false, completed = false;
};
std::shared_ptr<Batch> deferred;
#endif
uint64_t serial = 0;
struct Fence {
    uint64_t serial;
    Future future;
    const char* operation;
};
std::deque<Fence> fences;
constexpr auto spontaneous = CallbackMode::AllowSpontaneous;

// Optional browser telemetry. Only accept an explicitly non-fallback adapter.
EM_JS(int, hardware, (WGPUAdapter handle), {
    const a = WebGPU.getJsObject(handle);
    const { vendor, architecture, device, description } = a.info;
    const isFallbackAdapter = a.info.isFallbackAdapter ?? a.isFallbackAdapter;
    globalThis.runtimeTrace?.adapter({vendor, architecture, device, description, isFallbackAdapter});
    return isFallbackAdapter === false;
});

void fail(const char* stage, StringView reason = {}) {
    failed = true;
    readSlot.close();
    // A late map callback can still arrive after loss or timeout. Revoke all
    // host pointers before returning an error to the caller.
    for (auto& c : pending) {
        CL_COMMAND(ASYNC, "failed", "command", c);
        c->cancel([&] { c->staging.Unmap(); c->discardStaging(); });
    }
#ifdef CLWEBGPU_BATCH
    deferred.reset();
#endif
    pending.clear();
    fences.clear();
    notifyEvents();
    CL_LOG(ERROR, "failure", stage);
    const std::string_view text = reason;
    EM_ASM({
        const msg = UTF8ToString($0) + ($2 ? " " + UTF8ToString($1, $2) : "");
        console.error(msg);
        globalThis.runtimeTrace?.error(msg);
    }, stage, text.data(), text.size());
}

bool awaitFuture(const char* operation, Future future) {
    if (failed || suspended) return false;
    CL_TRACE(trace::emit("ASYNC", "suspend", operation, trace::correlation(), waitingCommand));
    auto result = suspend(suspended, [&] {
        EM_ASM({ globalThis.runtimeTrace?.begin(UTF8ToString($0)); }, operation);
        auto status = instance.WaitAny(future, 10000000000ULL);
        EM_ASM({ globalThis.runtimeTrace?.end(!!$0); }, status == WaitStatus::Success);
        return status;
    });
    CL_TRACE(trace::emit("ASYNC", "resume", operation, trace::correlation(), waitingCommand,
                         {{"success",result == WaitStatus::Success}}));
    if (result != WaitStatus::Success) fail(operation, "WebGPU wait timed out or failed");
    return !failed;
}

wgpu::Buffer buffer(size_t n, BufferUsage usage) {
    BufferDescriptor desc{};
    desc.size = n;
    desc.usage = usage;
    return device.CreateBuffer(&desc);
}

wgpu::Buffer acquireStaging(size_t bytes) {
    return readSlot.take(bytes, [](size_t n) {
        return buffer(n, BufferUsage::CopyDst | BufferUsage::MapRead);
    });
}

// All logical queues share a single ordered GPUQueue. Map promises and error
// scopes may settle out of order. Publish reads and events in submission order.
void progress() {
    while (!pending.empty()) {
        auto c = pending.front();
        if (!c->validated || !c->done) break;
        if (c->mapped) {
            const auto* data = c->staging.GetConstMappedRange(0, c->bytes);
            if (!c->copy(data, [&] { c->staging.Unmap(); })) return fail("Empty mapped range");
        }
        CL_TRACE(if (c->staging) CL_COMMAND(ASYNC, "readback", "unmapped", c, {"bytes",c->bytes}));
        c->resources.clear();
        c->executable.reset();
        // Both map and validation have completed and copy() has unmapped.
        if (c->staging) readSlot.retired(c->bytes, std::move(c->staging));
        c->uniform = nullptr;
        c->scratch = nullptr;
        CL_TRACE(c->temporary.close());
        c->state = EventState::complete;
        CL_COMMAND(ASYNC, "complete", "command", c);
        pending.pop_front();
    }
    notifyEvents();
}

Ticket begin() {
    auto c = std::make_shared<Command>();
    c->serial = ++serial;
    pending.push_back(c);
    CL_COMMAND(ASYNC, "queued", "command", c);
    device.PushErrorScope(ErrorFilter::Validation);
    return c;
}

void validateEncoding(const Ticket& c) {
    auto validation = device.PopErrorScope(spontaneous,
        [c](PopErrorScopeStatus status, ErrorType type, StringView message) {
            if (status != PopErrorScopeStatus::Success || type != ErrorType::NoError)
                return fail("Command validation", message);
            CL_COMMAND(ASYNC, "callback", "validated", c);
            c->validated = true;
            progress();
        });
    fences.push_back({c->serial, validation, "validation"});
}

Ticket submit(const Ticket& c) {
    c->state = EventState::submitted;
    CL_COMMAND(ASYNC, "submitted", "command", c);
    validateEncoding(c);
    if (c->staging) {
        CL_COMMAND(ASYNC, "map", "request", c, {"bytes",c->bytes});
        auto mapping = c->staging.MapAsync(MapMode::Read, 0, c->bytes, spontaneous,
            [c](MapAsyncStatus status, StringView message) {
                if (status != MapAsyncStatus::Success) {
                    c->discardStaging();
                    return fail("MapAsync", message);
                }
                CL_COMMAND(ASYNC, "callback", "mapped", c);
                if (!c->mapReady([&] { c->staging.Unmap(); })) {
                    c->discardStaging();
                    return;
                }
                c->done = true;
                progress();
            });
        fences.push_back({c->serial, mapping, "map"});
    } else {
        auto completion = device.GetQueue().OnSubmittedWorkDone(spontaneous,
            [c](QueueWorkDoneStatus status, StringView message) {
                CL_COMMAND(ASYNC, "callback", "workDone", c);
                if (status != QueueWorkDoneStatus::Success) return fail("Queue completion", message);
                c->done = true;
                progress();
            });
        fences.push_back({c->serial, completion, "completion"});
    }
    return c;
}

bool drain(uint64_t through) {
    // Consume even already-settled futures through the public Emdawn API.
    while (!fences.empty() && fences.front().serial <= through) {
        auto f = fences.front();
        fences.pop_front();
        CL_TRACE(waitingCommand = f.serial);
        const bool ok = awaitFuture(f.operation, f.future);
        CL_TRACE(waitingCommand = 0);
        if (!ok) return false;
    }
    return true;
}
} // namespace

void abortSubmission() noexcept {
    if (!failed) fail("WebGPU submission or wait failed");
}
bool available() { return device && !failed && !closing; }
const Capabilities& capabilities() { return caps; }

#ifdef CLWEBGPU_BATCH
// A completion alone does not establish successful submission. Retire only
// after both shared callbacks and each member's encoding scope succeeded.
static void settle(const std::shared_ptr<Batch>& group) {
    if (failed || !group->accepted || !group->completed) return;
    for (const auto& c : group->members) {
        CL_COMMAND(ASYNC, "callback", "workDone", c);
        c->done = true;
    }
    progress();
}

bool flush() noexcept {
    if (!deferred) return available();
    auto group = std::move(deferred);
    try {
        auto queue = device.GetQueue();
        const auto last = group->members.back()->serial;
        for (const auto& c : group->members) {
            c->state = EventState::submitted;
            CL_COMMAND(ASYNC, "submitted", "command", c);
        }
        CL_LOG(WEBGPU, "submit", "batch", {"count",group->members.size()});
        device.PushErrorScope(ErrorFilter::Validation);
        queue.Submit(group->buffers.size(), group->buffers.data());
        group->buffers.clear();
        auto checked = device.PopErrorScope(spontaneous,
            [group](PopErrorScopeStatus status, ErrorType type, StringView message) {
                if (status != PopErrorScopeStatus::Success || type != ErrorType::NoError)
                    return fail("Batch validation", message);
                group->accepted = true;
                settle(group);
            });
        if (failed) return false;
        fences.push_back({last, checked, "batch validation"});
        auto completed = queue.OnSubmittedWorkDone(spontaneous,
            [group](QueueWorkDoneStatus status, StringView message) {
                if (status != QueueWorkDoneStatus::Success) return fail("Batch completion", message);
                group->completed = true;
                settle(group);
            });
        if (failed) return false;
        fences.push_back({last, completed, "completion"});
        return true;
    } catch (...) {
        abortSubmission();
        return false;
    }
}
#else
static constexpr bool flush() { return true; }
#endif

bool open() {
    if (instance || failed) return available();
    const InstanceFeatureName feature = InstanceFeatureName::TimedWaitAny;
    InstanceDescriptor desc{};
    desc.requiredFeatureCount = 1;
    desc.requiredFeatures = &feature;
    instance = CreateInstance(&desc);
    if (!instance) return false;

    // All asynchronous callbacks own their results, even if WaitAny times out.
    auto adapter = std::make_shared<Adapter>();
    RequestAdapterOptions options{};
    options.powerPreference = PowerPreference::HighPerformance;
    auto request = instance.RequestAdapter(&options, spontaneous,
        [adapter](RequestAdapterStatus status, Adapter value, StringView msg) {
            if (status != RequestAdapterStatus::Success) return fail("RequestAdapter", msg);
            *adapter = std::move(value);
        });
    if (!awaitFuture("adapter", request) || !*adapter || !hardware(adapter->Get())) return false;
    AdapterInfo info{};
    if (adapter->GetInfo(&info) != Status::Success) return false;
    caps.vendor = std::string_view(info.vendor);
    caps.name = std::string_view(info.description);
    if (caps.name.empty()) caps.name = "WebGPU hardware adapter";

    DeviceDescriptor config{};
    config.SetDeviceLostCallback(spontaneous, [](const Device&, DeviceLostReason reason, StringView message) {
        CL_LOG(ASYNC, "callback", "deviceLoss", {"deliberate",deliberateLoss(closing, reason == DeviceLostReason::Destroyed)});
        if (deliberateLoss(closing, reason == DeviceLostReason::Destroyed)) destroyed = true;
        else fail("Device lost", message);
    });
    config.SetUncapturedErrorCallback([](const Device&, ErrorType, StringView message) {
        fail("Uncaptured WebGPU error", message);
    });
    auto future = adapter->RequestDevice(&config, spontaneous,
        [](RequestDeviceStatus status, Device value, StringView msg) {
            if (status != RequestDeviceStatus::Success) return fail("RequestDevice", msg);
            if (!failed) device = std::move(value);
        });
    if (!awaitFuture("device", future) || !device) return false;
    wgpu::Limits l{};
    if (device.GetLimits(&l) != Status::Success || !l.maxBindGroups ||
        !l.minStorageBufferOffsetAlignment || bindingAlignment % l.minStorageBufferOffsetAlignment) {
        fail("Missing device limits");
        return false;
    }
    EM_ASM({
        globalThis.runtimeTrace?.limits?.({
            maxBufferSize:$0, maxStorageBufferBindingSize:$1, maxComputeWorkgroupSizeX:$2,
            maxComputeInvocationsPerWorkgroup:$3, maxComputeWorkgroupsPerDimension:$4,
            maxStorageBuffersPerShaderStage:$5, maxUniformBufferBindingSize:$6,
            maxComputeWorkgroupStorageSize:$7, maxBindingsPerBindGroup:$8, maxUniformBuffersPerShaderStage:$9
        });
    }, double(l.maxBufferSize), double(l.maxStorageBufferBindingSize), l.maxComputeWorkgroupSizeX,
       l.maxComputeInvocationsPerWorkgroup, l.maxComputeWorkgroupsPerDimension,
       l.maxStorageBuffersPerShaderStage, double(l.maxUniformBufferBindingSize),
       l.maxComputeWorkgroupStorageSize, l.maxBindingsPerBindGroup, l.maxUniformBuffersPerShaderStage);
    caps.maxAllocation = std::min(l.maxBufferSize, l.maxStorageBufferBindingSize);
    caps.bindings = {l.maxBindingsPerBindGroup, l.maxStorageBuffersPerShaderStage,
                     l.maxUniformBuffersPerShaderStage, l.maxUniformBufferBindingSize,
                     l.maxComputeWorkgroupStorageSize};
    caps.dispatch = {{l.maxComputeWorkgroupSizeX,l.maxComputeWorkgroupSizeY,l.maxComputeWorkgroupSizeZ},
                     l.maxComputeInvocationsPerWorkgroup,{l.maxComputeWorkgroupsPerDimension,
                       l.maxComputeWorkgroupsPerDimension, l.maxComputeWorkgroupsPerDimension}};
    return true;
}

std::vector<Executable> compile(const Package& package, std::string& log) {
    if (!flush()) { log = "Submission failed"; return {}; }
    ShaderSourceWGSL source{};
    source.code = StringView(package.wgsl.data(), package.wgsl.size());
    ShaderModuleDescriptor desc{};
    desc.nextInChain = &source;
    // A bad program is a build error. Capture validation at its source before
    // the device's uncaptured-error callback can poison unrelated programs.
    struct Diagnostics { bool ok = false; std::string messages; };
    auto diagnostics = std::make_shared<Diagnostics>();
    device.PushErrorScope(ErrorFilter::Validation);
    auto module = device.CreateShaderModule(&desc);
    auto validation = device.PopErrorScope(spontaneous,
        [diagnostics](PopErrorScopeStatus status, ErrorType type, StringView text) noexcept {
            if (status != PopErrorScopeStatus::Success ||
                (type != ErrorType::NoError && type != ErrorType::Validation)) {
                fail("Shader validation scope", text);
                return;
            }
            diagnostics->ok = type == ErrorType::NoError;
            if (!diagnostics->ok) {
                try { diagnostics->messages.assign(std::string_view(text)); }
                catch (...) { fail("Unable to save shader diagnostics"); }
            }
        });
    if (!awaitFuture("shader validation", validation) || !diagnostics->ok) {
        log = "Shader validation failed\n" + diagnostics->messages;
        return {};
    }
    diagnostics->ok = false;
    CL_LOG(WEBGPU, "module", "WGSL", {"bytes", package.wgsl.size()}, {"created",bool(module)});
    if (!module) { log = "WebGPU shader module creation failed"; return {}; }
    auto info = module.GetCompilationInfo(spontaneous,
        [diagnostics](CompilationInfoRequestStatus status, const CompilationInfo* result) noexcept {
            if (status != CompilationInfoRequestStatus::Success || !result) return;
            try {
                diagnostics->ok = true;
                for (size_t i = 0; i < result->messageCount; ++i) {
                    const auto& m = result->messages[i];
                    if (m.type == CompilationMessageType::Error) diagnostics->ok = false;
                    std::string_view text = m.message;
                    diagnostics->messages.append(text).append("\n");
                    EM_ASM({ globalThis.runtimeTrace?.diagnostic?.(UTF8ToString($0,$1), !!$2); },
                           text.data(), text.size(), m.type == CompilationMessageType::Error);
                }
            } catch (...) {
                diagnostics->ok = false;
                fail("Unable to save compilation diagnostics");
            }
        });
    if (!awaitFuture("compilation", info) || !diagnostics->ok) {
        log = "WGSL compilation failed\n" + diagnostics->messages;
        return {};
    }
    std::vector<Executable> result;
    for (auto& entry : package.entries) {
        auto pipeline = std::make_shared<Pipeline>();
        ComputePipelineDescriptor cfg{};
        cfg.compute.module = module;
        cfg.compute.entryPoint = entry.wgslName.c_str();
        auto creation = device.CreateComputePipelineAsync(&cfg, spontaneous,
            [pipeline, diagnostics](CreatePipelineAsyncStatus status, ComputePipeline value, StringView message) {
                if (status == CreatePipelineAsyncStatus::Success) pipeline->value = std::move(value);
                else {
                    try { diagnostics->messages.append(std::string_view(message)); }
                    catch (...) { fail("Unable to save pipeline diagnostics"); }
                }
            });
        if (!awaitFuture("pipeline", creation) || !pipeline->value) {
            log = "Pipeline failed for " + entry.name + "\n" + diagnostics->messages;
            return {};
        }
        CL_TRACE(pipeline->label.open("pipeline"));
        CL_LOG(WEBGPU, "pipeline", entry.wgslName.c_str(), {"id",pipeline->label.id});
        CL_LOG(WEBGPU, "workgroup", entry.wgslName.c_str(), {"pipeline",pipeline->label.id},
               {"x",entry.local[0]}, {"y",entry.local[1]}, {"z",entry.local[2]},
               {"staticBytes",entry.workgroupBytes()}, {"tileA",entry.tileBytes[0]}, {"tileB",entry.tileBytes[1]},
               {"localArguments",0}, {"dynamicBytes",0}, {"limit",caps.bindings.maxWorkgroupBytes});
        result.push_back(std::move(pipeline));
    }
    log = "Loaded verified ahead-of-time package\n" + diagnostics->messages;
    return result;
}

Storage allocate(size_t n, const void* initial) {
    if (!flush()) return {};
    auto allocated = std::make_shared<bool>(false);
    device.PushErrorScope(ErrorFilter::OutOfMemory);
    auto b = buffer(n, BufferUsage::Storage | BufferUsage::CopySrc | BufferUsage::CopyDst);
    auto result = device.PopErrorScope(spontaneous,
        [allocated](PopErrorScopeStatus status, ErrorType type, StringView message) {
            *allocated = status == PopErrorScopeStatus::Success && type == ErrorType::NoError;
            if (!*allocated && type != ErrorType::OutOfMemory) fail("Allocation error scope",message);
        });
    if (!awaitFuture("allocation",result) || !*allocated || !b) return {};
    if (initial) device.GetQueue().WriteBuffer(b, 0, initial, n);
    auto resultBuffer = std::make_shared<Buffer>(Buffer{std::move(b), n});
    CL_TRACE(resultBuffer->label.open("storage",n));
    return resultBuffer;
}

// All accepted logical queues issue to one FIFO. A queue-work-done fence
// also waits for earlier host copies through ordered publication in progress().
Ticket checkpoint(std::vector<Binding> resident) {
    if (!flush()) return {};
    auto c=begin();
    c->resources=std::move(resident);
    return submit(c);
}

Ticket rectangular(Storage src, Storage dst, Rect from, Rect to, const void* input, void* output) {
    if (!flush()) return {};
    const size_t w=from.width, n=w*from.rows;
    std::vector<std::byte> packed;
    if (input) {
        packed.resize(n);
        for (size_t i=0;i<from.rows;++i)
            std::memcpy(packed.data()+i*w,static_cast<const std::byte*>(input)+from.at(i),w);
    }
    auto c=begin();
    if (src) c->resources.push_back({0,src});
    if (dst) c->resources.push_back({1,dst});
    auto encoder=device.CreateCommandEncoder();
    auto queue=device.GetQueue();
    if (output) {
        c->bytes=n;
        c->destination=output;
        c->scatter=to;
        c->staging=acquireStaging(n);
        CL_TRACE(c->temporary.open("staging",n,c->serial));
        for (size_t i=0;i<from.rows;++i)
            encoder.CopyBufferToBuffer(src->value,from.at(i),c->staging,i*w,w);
    } else if (input || src==dst) {
        c->scratch=buffer(n,BufferUsage::CopyDst|BufferUsage::CopySrc);
        if (input) queue.WriteBuffer(c->scratch,0,packed.data(),n);
        else for (size_t i=0;i<from.rows;++i)
            encoder.CopyBufferToBuffer(src->value,from.at(i),c->scratch,i*w,w);
        for (size_t i=0;i<to.rows;++i)
            encoder.CopyBufferToBuffer(c->scratch,i*w,dst->value,to.at(i),w);
    } else {
        for (size_t i=0;i<from.rows;++i)
            encoder.CopyBufferToBuffer(src->value,from.at(i),dst->value,to.at(i),w);
    }
    CL_COMMAND(WEBGPU,"rect",input?"upload":output?"readback":"copy",c,{"bytes",n},{"rows",from.rows});
    auto commands=encoder.Finish();
    queue.Submit(1,&commands);
    return submit(c);
}

Ticket write(Storage b, size_t offset, size_t n, const void* src) {
    if (!flush()) return {};
    auto c = begin();
    c->resources.push_back({0, b});
    CL_COMMAND(WEBGPU, "write", "storage", c, {"id",b->label.id}, {"offset",offset}, {"bytes",n});
    // GPUQueue.writeBuffer takes a byte snapshot before returning.
    device.GetQueue().WriteBuffer(b->value, offset, src, n);
    return submit(c);
}

// Internal device primitive, independent of application registries. Each
// invocation owns whole destination words. Adjacent partial bytes are
// preserved without mapping either allocation. Root sizes are multiples of
// four and fit wasm32, so p, end and all word indices are representable.
const char* transferProgram();
static ComputePipeline makeByteTransfer() {
    ShaderSourceWGSL source{};
    source.code = transferProgram();
    ShaderModuleDescriptor desc{};
    desc.nextInChain = &source;
    ComputePipelineDescriptor spec{};
    spec.compute.module = device.CreateShaderModule(&desc);
    spec.compute.entryPoint = "move_bytes";
    return device.CreateComputePipeline(&spec);
}

Ticket moveBytes(Storage src, Storage dst, size_t from, size_t to, size_t n,
                 std::span<const std::byte> pattern) {
    if (!flush()) return {};
    auto c = begin();
    c->resources.push_back({1, dst});
    if (src) c->resources.push_back({0, src});
    auto encoder = device.CreateCommandEncoder();
    auto queue = device.GetQueue();
    const bool direct = src && !((from | to | n) & 3);
    wgpu::Buffer input;
    uint32_t mask = UINT32_MAX;
    if (!src) {
        // Snapshot at most 128 bytes. For subword patterns replicate to a
        // complete word before WriteBuffer, never read past the caller's data.
        std::byte seed[128];
        const size_t size = std::max<size_t>(4, pattern.size());
        for (size_t i = 0; i < size; i += pattern.size())
            std::memcpy(seed + i, pattern.data(), pattern.size());
        c->scratch = buffer(size, BufferUsage::Storage | BufferUsage::CopyDst);
        queue.WriteBuffer(c->scratch, 0, seed, size);
        input = c->scratch;
        mask = pattern.size() - 1;
    } else if (src == dst) {
        // WebGPU prohibits a same-object copy even for disjoint intervals.
        // Snapshot the aligned covering range before any destination write,
        // including when non-overlapping bytes share a word.
        const size_t start = from & ~size_t(3);
        const size_t size = ((from + n + 3) & ~size_t(3)) - start;
        c->scratch = buffer(size, BufferUsage::CopyDst | BufferUsage::CopySrc | BufferUsage::Storage);
        encoder.CopyBufferToBuffer(src->value, start, c->scratch, 0, size);
        input = c->scratch;
        from -= start;
    } else input = src->value;
    if (direct) {
        encoder.CopyBufferToBuffer(input, from, dst->value, to, n);
    } else {
        if (!byteTransfer) byteTransfer = makeByteTransfer();
        const uint32_t args[]{uint32_t(from), uint32_t(to), uint32_t(to+n), mask};
        c->uniform = buffer(sizeof args, BufferUsage::Uniform | BufferUsage::CopyDst);
        queue.WriteBuffer(c->uniform, 0, args, sizeof args);
        BindGroupEntry entries[3]{};
        entries[0].buffer = input;
        entries[1].buffer = dst->value;
        entries[2].buffer = c->uniform;
        for (unsigned i = 0; i < 3; ++i) {
            entries[i].binding = i;
            entries[i].size = entries[i].buffer.GetSize();
        }
        BindGroupDescriptor desc{};
        desc.layout = byteTransfer.GetBindGroupLayout(0);
        desc.entries = entries;
        desc.entryCount = 3;
        auto group = device.CreateBindGroup(&desc);
        auto pass = encoder.BeginComputePass();
        pass.SetPipeline(byteTransfer);
        pass.SetBindGroup(0, group);
        const size_t words = ((to+n-1)>>2) - (to>>2) + 1;
        pass.DispatchWorkgroups(std::min<size_t>((words+63)/64, 65535));
        pass.End();
    }
    CL_COMMAND(WEBGPU, "transfer", src ? "copy" : "fill", c,
               {"id",dst->label.id}, {"bytes",n}, {"direct",direct}, {"same",src==dst});
    auto commands = encoder.Finish();
    queue.Submit(1, &commands);
    return submit(c);
}

Ticket read(Storage b, size_t offset, size_t n, void* dst) {
    if (!flush()) return {};
    auto c = begin();
    c->resources.push_back({0, b});
    c->bytes = n;
    c->destination = dst;
    c->staging = acquireStaging(n);
    CL_TRACE(c->temporary.open("staging",n,c->serial));
    CL_COMMAND(WEBGPU, "copy", "readback", c, {"id",b->label.id}, {"offset",offset}, {"bytes",n});
    auto encoder = device.CreateCommandEncoder();
    encoder.CopyBufferToBuffer(b->value, offset, c->staging, 0, n);
    auto commands = encoder.Finish();
    device.GetQueue().Submit(1, &commands);
    return submit(c);
}

Ticket launch(Executable pipeline, std::vector<Binding> bindings, unsigned binding,
              std::span<const std::byte> pod, Size groups, const void* owner) {
#ifdef CLWEBGPU_BATCH
    if (deferred && deferred->owner != owner && !flush()) return {};
#else
    (void)owner;
#endif
    std::vector<BindGroupEntry> entries(bindings.size() + !pod.empty());
    auto c = begin();
    c->executable = pipeline;
    c->resources = std::move(bindings);
    for (size_t i = 0; i < c->resources.size(); ++i) {
        const auto& resource = c->resources[i];
        CL_COMMAND(WEBGPU, "bind", "storage", c, {"binding",resource.binding}, {"id",resource.storage->label.id});
        entries[i].binding = resource.binding;
        entries[i].buffer = resource.storage->value;
        entries[i].offset = resource.offset;
        entries[i].size = resource.size;
    }
    if (!pod.empty()) {
        c->uniform = buffer(pod.size(), BufferUsage::Uniform | BufferUsage::CopyDst);
        device.GetQueue().WriteBuffer(c->uniform, 0, pod.data(), pod.size());
        CL_TRACE(c->temporary.open("uniform",pod.size(),c->serial));
        CL_COMMAND(WEBGPU, "bind", "uniform", c, {"binding",binding}, {"id",c->temporary.id});
        entries.back().binding = binding;
        entries.back().buffer = c->uniform;
        entries.back().size = pod.size();
    }
    BindGroupDescriptor desc{};
    desc.layout = pipeline->value.GetBindGroupLayout(0);
    desc.entryCount = entries.size();
    desc.entries = entries.data();
    auto group = device.CreateBindGroup(&desc);
    auto encoder = device.CreateCommandEncoder();
    auto pass = encoder.BeginComputePass();
    pass.SetPipeline(pipeline->value);
    pass.SetBindGroup(0, group);
    CL_COMMAND(WEBGPU, "dispatch", "workgroups", c, {"pipeline",pipeline->label.id}, {"x",groups[0]}, {"y",groups[1]}, {"z",groups[2]});
    pass.DispatchWorkgroups(groups[0], groups[1], groups[2]);
    pass.End();
    auto commands = encoder.Finish();
#ifdef CLWEBGPU_BATCH
    if (owner) {
        if (!deferred) {
            deferred = std::make_shared<Batch>();
            deferred->owner = owner;
        }
        deferred->members.push_back(c);
        deferred->buffers.push_back(std::move(commands));
        // Never carry an open validation scope across OpenCL API calls.
        validateEncoding(c);
        if (failed || (deferred->members.size() >= 32 && !flush())) return {};
        return c;
    }
#endif
    device.GetQueue().Submit(1, &commands);
    return submit(c);
}

#ifdef CLWEBGPU_TRACE
uint64_t serialOf(const Ticket& c) { return c->serial; }
#endif
EventState status(const Ticket& c) { return c->state; }
bool wait(const Ticket& c) {
    if (!flush()) return false;
    if (!c) return available();
    return drain(c->serial) && c->state == EventState::complete;
}
bool shutdown() {
    if (!device || closing || suspended) return false;
    const bool complete = available() && flush() && drain(serial) && pending.empty();
    // Fatal loss cancels commands in fail(). Retire the handle even on that
    // path, without converting the failed drain to a successful shutdown.
    if (!complete && !failed) fail("Unable to retire GPU work");
    closing = true;
    CL_LOG(WEBGPU, "destroy", "device");
    byteTransfer = nullptr;
    readSlot.close();
    device.Destroy();
    device = nullptr;
    return complete && destroyed && !failed;
}
}
