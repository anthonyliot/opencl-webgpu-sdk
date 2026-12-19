#include "trace.hpp"
#include <cstddef>
#include <cstring>
#include <emscripten.h>

namespace clwebgpu::trace {
// wasm32 field layout. Only named numbers and developer-selected labels cross
// this boundary. No source strings, user arguments or memory addresses.
static_assert(sizeof(Field) == 16 && offsetof(Field,value) == 8);
EM_JS(int, wantStack, (), {
    return !!globalThis.clDiagnostic?.captureStacks;
});
EM_JS(void, record, (const char* cat, const char* action, const char* label, unsigned call,
                     double command, const void* data, int size, int level, const char* stack), {
    try {
        const target = globalThis.clDiagnostic;
        const category = UTF8ToString(cat);
        if (!target?.enabled(category, level)) return;
        const args = {};
        for (let i = 0; i < size; ++i) {
            const p = data + 16*i;
            args[UTF8ToString(HEAPU32[p>>>2])] = HEAPF64[(p+8)>>>3];
        }
        target.emit(category, UTF8ToString(action), UTF8ToString(label), call, command, args,
                    level, stack ? UTF8ToString(stack) : "");
    } catch (error) {
        console.warn("CL_TRACE record unavailable");
    }
});

void emit(const char* category, const char* action, const char* name, unsigned call,
          uint64_t command, Fields fields, int detail) noexcept {
    char stack[2048];
    const char* frames = nullptr;
    if (std::strcmp(action, "enter") == 0 && wantStack()) {
        stack[0] = 0;
        emscripten_get_callstack(EM_LOG_JS_STACK | EM_LOG_NO_PATHS, stack, sizeof(stack));
        stack[sizeof(stack)-1] = 0;
        frames = stack;
    }
    record(category, action, name, call, command, fields.begin(), fields.size(), detail, frames);
}
}
