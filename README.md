# OpenCL-WebGPU 0.4.0-alpha.5

Build a small OpenCL C or C++ application for a WebGPU browser with upstream Emscripten. The same application can use native OpenCL on the desktop. This experimental source kit has a [bounded API](API.md) and makes no OpenCL conformance claim.

## Entry point and upgrade notes

**Use `int main(int argc, char **argv)` for returning C and C++ hosts.** The generated registry invokes this signature. A zero-parameter C main can link with a WebAssembly function-signature warning and trap before the first GPU call. Treat that warning as a build failure. Keep the exact source bytes and options paired with their generated registry.

For an upgrade from the previous preview, use a new installation directory and reconfigure each application in a fresh build directory. Rebuild the final JS and Wasm pair. Existing archive and source hashes remain valid only for their original release. Keep the old installation for rollback. An installed kit can move as a unit with its sdk, cache and ports directories. Set EM_CACHE, EM_PORTS and OpenCL_DIR to the new paths. Keep the verified Emscripten and external compiler installations available.

The host-access test records an Apple native implementation accepting mutually exclusive host-access flag pairs. The port rejects those combinations. Treat negative argument cases as API checks, not cross-platform numerical comparisons. The precompiled Wasm test suite targets Apple Silicon. A different browser using the same GPU does not establish independent GPU coverage.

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

## What changed in alpha.5

Applications can now call `clGetExtensionFunctionAddressForPlatform` and the deprecated `clGetExtensionFunctionAddress`. The extension list is empty, so both return null. This lets a portable program check an optional feature and continue with its buffer path. Link core functions directly. No GL sharing, extension implementation, dynamic loader or additional kernel admission is enabled.

Seven additional `clGetDeviceInfo` selectors describe the single root device. Its parent is null and its reference count is one. There are no built-in kernels, supported partition types, sub-devices or affinity domains. The two partition property lists each contain one zero terminator. AOT programs belong to the application registry.

On the tested Apple M1 Max, native OpenCL reported success and eight bytes for `CL_DEVICE_PARENT_DEVICE` while leaving a nonzero destination unchanged. The [C and C++ discovery example](samples/consumers/extension-discovery/main.c) records this difference and verifies all 64 transferred words before shutdown. The WebGPU port explicitly writes the null value.

With the prerequisites and environment from the installation section, run the discovery example from the extracted root.

```sh
cmake -G Ninja -S samples/consumers/extension-discovery -B "$WORK/query-native" -DCLHPP_INCLUDE_DIR="$WORK/kit/sdk/include"
cmake --build "$WORK/query-native"
"$WORK/query-native/probe"
emcmake cmake -G Ninja -S samples/consumers/extension-discovery -B "$WORK/query-web" -DOpenCL_DIR="$WORK/kit/sdk/lib/cmake/OpenCL"
cmake --build "$WORK/query-web"
printf '%s\n' '<!doctype html><pre id="log"></pre><script>const write=x=>document.getElementById("log").textContent+=x+"\n";var Module={print:write,printErr:write,onAbort:write}</script><script src="probe.js"></script>' > "$WORK/query-web/index.html"
python3 -m http.server 8001 --bind 127.0.0.1 --directory "$WORK/query-web"
```

Open http://127.0.0.1:8001/ in a hardware WebGPU browser. Expect `PASS C and CLHPP extension discovery, root metadata and 64 buffer words`. The transfer-only build needs no kernel package.

**Keep linked debug builds local.** The Emdawn translation unit can embed its build-machine path in debug Wasm. Moving the installation can change the linked debug output. This source release contains no built binaries. The eager queue, wait behavior and requirement for explicit slicing remain unchanged.

## Additional behavior in this preview

The [API matrix](API.md) covers 88 OpenCL 1.2 declarations. This preview supports 33 within scope, restricts 29, explicitly refuses three and omits 23. Buffer host-access flags constrain transfers even if the kernel may read and write. Parent restrictions follow sub-buffers. Queue barriers and markers remain in-order. Image discovery reports zero formats. No image operations are enabled. Some Apple native drivers report a single-work-item task as an NDRange event. This port preserves the task command type.

The [host-access example](samples/consumers/host-access/CMakeLists.txt) uses both C and C++ bindings. For native builds supply CLHPP_INCLUDE_DIR pointing to the installed SDK include directory. The [slices example](samples/consumers/slices/CMakeLists.txt) supplies its own unsigned base argument and dispatches separate, checked ranges of eight-lane workgroups. It validates 524,304 logical IDs over three commands and checks a near-32-bit-limit case. Only the application knows how to interpret its base. Global offsets and transparent partitioning remain disabled. Do not assume that splitting preserves other built-ins or synchronization.

Use a fresh installation directory and a fresh build directory when upgrading. Do not mix archives and caches from different versions. The default wait deadline policy remains unchanged.
