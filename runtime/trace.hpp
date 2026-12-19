#pragma once

// All arguments, including identifier lookups, disappear in normal builds.
#ifdef CLWEBGPU_TRACE
#include <cstdint>
#include <initializer_list>

namespace clwebgpu::trace {
struct Field {
    const char* name;
    double value;
    template <class T> Field(const char* key, T v) : name(key), value(static_cast<double>(v)) {}
};
using Fields = std::initializer_list<Field>;
inline unsigned objects = 0, calls = 0;
struct Call;
inline Call* current = nullptr;
unsigned correlation() noexcept;
void emit(const char* category, const char* action, const char* name, unsigned call, uint64_t command,
          Fields fields = {}, int detail = 1) noexcept;

struct Call {
    const char* name;
    Call* parent = current;
    unsigned id = ++calls;
    int code = 0;
    Call(const char* api, Fields fields) noexcept : name(api) {
        current = this;
        emit("API", "enter", name, id, 0, fields);
    }
    int result(int status) noexcept { return code = status; }
    ~Call() {
        emit("API", "return", name, id, 0, {{"status",code}});
        if (code) emit("ERROR", "rejected", name, id, 0, {{"status",code}});
        current = parent;
    }
};
inline unsigned correlation() noexcept { return current ? current->id : 0; }
}
#define CL_CALL(...) trace::Call traceCall(__func__, {__VA_ARGS__})
#define CL_RESULT(...) traceCall.result(__VA_ARGS__)
#define CL_TRACE(...) do { __VA_ARGS__; } while (false)
#define CL_LOG(category, action, name, ...) \
    trace::emit(#category, action, name, trace::correlation(), 0, {__VA_ARGS__})
#define CL_COMMAND(category, action, name, ticket, ...) \
    trace::emit(#category, action, name, (ticket)->origin, (ticket)->serial, {__VA_ARGS__})
#else
#define CL_CALL(...)
#define CL_RESULT(...) __VA_ARGS__
#define CL_TRACE(...)
#define CL_LOG(...)
#define CL_COMMAND(...)
#endif
