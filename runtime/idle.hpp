#pragma once
#include <cstdint>
// Private single-owner experiment only. post must queue one future owner
// turn, never call into a running Wasm stack. Tokens are not reusable.
namespace clwebgpu::idle {
using Token=std::uint64_t;
using Post=void (*)(Token) noexcept;
bool attach(Post) noexcept;
bool run(Token) noexcept;
bool pause(bool) noexcept;
}
