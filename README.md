# OpenCL-WebGPU 0.4.0-alpha.3

Build a small OpenCL C or C++ application for a WebGPU browser with upstream Emscripten. The same application can use native OpenCL on the desktop. This experimental source kit has a [bounded API](API.md) and makes no OpenCL conformance claim.

## Platform and installation

The build host is Apple Silicon macOS. Qualification targets a local Apple GPU and hardware WebGPU. Other GPU vendors, Windows, Linux, general mobile use and a second clean Mac remain unqualified. No compiler executable, application binary, third-party headers, gallery asset, or historical sample ships in this archive.

Check the archive against SHA256SUMS and the release digest before extraction. From the extracted root use [native tools](docs/SDK_TOOLCHAIN.md) including the pinned clspv build's Clang 24 and opencl-c-base.h, Node 26.15.0, rustup with Rust 1.95.0, CMake, Ninja and Xcode. Keep the exact tools on PATH. Run in a fresh directory without spaces. Build only trusted sources.

```sh
set -eu
export WORK="$(mktemp -d /tmp/clwgpu.XXXXXXXX)"
export RUSTUP_TOOLCHAIN=1.95.0 CARGO_TARGET_DIR="$WORK/rust"
rustup toolchain install 1.95.0 --profile minimal
node tools/check-native.mjs
node tools/stable-sdk.mjs "$WORK/stable"
export EM_CONFIG="$WORK/stable/emscripten.conf"
export PATH="$WORK/stable/install/emscripten:$PATH"
node tools/install-port.mjs --sdk "$WORK/kit"
export EM_CACHE="$WORK/kit/cache" EM_PORTS="$WORK/kit/ports"
cmake -G Ninja -S samples/consumers/gain -B "$WORK/native" -DOpenCL_INCLUDE_DIR="$WORK/kit/sdk/include"
cmake --build "$WORK/native"
(cd "$WORK/native" && ./gain)
emcmake cmake -G Ninja -S samples/consumers/gain -B "$WORK/web" -DOpenCL_DIR="$WORK/kit/sdk/lib/cmake/OpenCL"
cmake --build "$WORK/web"
printf '%s\n' '<!doctype html><pre id="log"></pre><script>const write=x=>document.getElementById("log").textContent+=x+"\n";var Module={print:write,printErr:write,onAbort:write}</script><script src="gain.js"></script>' > "$WORK/web/index.html"
python3 -m http.server 8000 --bind 127.0.0.1 --directory "$WORK/web"
```

Visit http://127.0.0.1:8000/ in a hardware WebGPU browser and check for `PASS gain 256`. Use a separate build directory with `-DOPENCL_WEBGPU_DEBUG=ON` or `-DOPENCL_WEBGPU_LTO=ON` for tracing or full LTO. The installer verifies input pins, downloads the external Khronos and Emdawn packages, builds four archive variants, and builds the host inspector with locked Cargo dependencies. A changed host pin requires independent verification. See [dependency notices](docs/SDK_NOTICES.md).

## Writing kernels

Use the [C++ example](samples/consumers/gain/CMakeLists.txt) or [C example](samples/consumers/counters/CMakeLists.txt). Link OpenCL::OpenCL and declare each program with opencl_add_program on Emscripten. Ship the exact source bytes and call clBuildProgram with the declared option string. The port resolves a precompiled application registry. Unknown identities fail. There is no browser OpenCL compiler or software fallback.

Use POLICY buffers-v1 for a checked OpenCL C 1.2 subset. The usual options string is empty. Exactly `-cl-kernel-arg-info` enables metadata for accepted automatic programs. PROFILE twice_v1 is a separate fixed example. Only validated scalar uint operations, direct one-dimensional indexing, selected guards and proved storage layouts qualify automatically. Float, float2 and float4 require explicit NUMERICS relaxed-fp32-v1 and application validation for finite values and rounding. No strict contraction guarantee. General loops, pointer graphs, images, arbitrary atomics, FP64 and general local memory fall outside this kit. Inspect rejection codes during CMake configuration.

Use disjoint buffers with room for every launched lane, zero offset, a divisible global range and declared workgroup variants. Keep nonblocking transfer storage alive until completion. Serialize Asyncify calls and drain the in-order queue before releasing handles. This SDK retains the eager backend. No general image, GL-sharing or out-of-order queue support.

Copyright © 2026 Anthony Liot. [MIT](LICENSE) applies to project-authored files. Review all linked code and kernel rights before redistributing an application.
