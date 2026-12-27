# OpenCL-WebGPU 0.4.0-alpha.6

**Experimental developer preview for Apple Silicon Macs.** [Download the source-only SDK and SHA256SUMS](https://github.com/anthonyliot/opencl-webgpu-sdk/releases/tag/v0.4.0-alpha.6). Preserve your previous SDK directory. Use a new installation and rebuild each application, including its generated registry, JavaScript and Wasm.

OpenCL-WebGPU lets a C or C++ host use an explicitly bounded set of OpenCL calls with upstream Emscripten, Emdawn and WebGPU. Build the same source against native OpenCL to obtain an independent comparison. The browser resolves precompiled applications. There is no runtime OpenCL compiler, CPU fallback or general OpenCL conformance claim.

## Changes since alpha.5

The [API matrix](API.md) accounts for 88 OpenCL 1.2 entry points. The existing 33 supported and 29 restricted entries retain their scope. Four calls enter experimental evaluation, one remains explicitly rejected and 21 remain missing. The four experimental calls are `clEnqueueMapBuffer`, `clEnqueueUnmapMemObject`, `clCreateUserEvent` and `clSetUserEventStatus`. No experimental call counts as supported.

* Experimental buffer mapping uses host staging and a four-byte-aligned window on a buffer or one aligned sub-buffer. Readback storage is explicitly retired after unmap. The idle staging cache remains disabled.
* Experimental user events let the single runtime owner release or fail queued work. See [event and map limits](#event-and-map-limits) before using these paths. No progress while the browser is suspended is guaranteed.
* The [C and C++ transfer examples](samples/consumers/joint-clients/CMakeLists.txt) exercise two queues, parent buffers, aliases, event ordering, completion and rejection. Keep any native comparison within the native driver's defined usage.

## Install from the reviewed archive

Use a native Apple Silicon shell, a fresh directory with no spaces, a hardware OpenCL device for native comparisons and a hardware WebGPU browser for web tests. Follow [pinned host tools](docs/SDK_TOOLCHAIN.md) for Xcode, Git, Python, CMake, Ninja, Node 26.15.0, clspv, its matching Clang and OpenCL headers, SPIRV-Tools and Naga. Use Rust 1.95.0. The web build targets stable upstream Emscripten 7.0.5. A matching version string alone is insufficient. A failed pin check stops installation.

Start in the directory containing the named release asset and SHA256SUMS. Use the SDK tarball attached to the release. GitHub’s automatically generated snapshots have different checksums. Compare the digest with the one in the release notes before extraction.

```sh
set -eu
shasum -a 256 -c SHA256SUMS
export WORK="$(mktemp -d /tmp/clwgpu.XXXXXXXX)"
tar -xzf opencl-webgpu-0.4.0-alpha.6-sdk-source.tar.gz -C "$WORK"
cd "$WORK/opencl-webgpu-0.4.0-alpha.6-sdk-source"
```

With the pinned native tools available on PATH, run the following from the extracted root. Use a shell with rustup for the Rust setup command. An existing verified Rust 1.95.0 installation on PATH also works.

```sh
export RUSTUP_TOOLCHAIN=1.95.0 CARGO_TARGET_DIR="$WORK/rust"
rustup toolchain install 1.95.0 --profile minimal
node tools/check-native.mjs
node tools/stable-sdk.mjs "$WORK/stable"
export EM_CONFIG="$WORK/stable/emscripten.conf"
export PATH="$WORK/stable/install/emscripten:$PATH"
node tools/install-port.mjs --sdk "$WORK/kit"
export EM_CACHE="$WORK/kit/cache" EM_PORTS="$WORK/kit/ports"
export SDK="$WORK/kit/sdk" OpenCL_DIR="$WORK/kit/sdk/lib/cmake/OpenCL"
```

The installer obtains hash-checked external inputs, builds ordinary and full-LTO runtime archives for production and debug, then builds the native inspector from locked dependencies. For an offline rebuild, reuse only a verified Emscripten toolchain and native prerequisites. Set EM_CONFIG and PATH to that toolchain, skip its download step, put the verified OpenCL-Headers.tar.gz, OpenCL-CLHPP.tar.gz and emdawn.zip in `$WORK/kit/inputs`, and provide the locked Cargo downloads and index with CARGO_NET_OFFLINE=true. Use new build directories. To relocate an installation, move sdk, ports and cache together and update the four environment variables above.

## Run native C and C++ controls

Use [counters in C](samples/consumers/counters/main.c), [gain in C++](samples/consumers/gain/main.cpp) or the transfer-only [splice](samples/consumers/joint-clients/splice.c) and [hinge](samples/consumers/joint-clients/hinge.cpp) programs. Use `int main(int argc, char **argv)` for returning applications so the generated entry point has the right signature. Treat Wasm signature warnings as build failures.

```sh
for app in counters gain; do
  cmake -G Ninja -S "samples/consumers/$app" -B "$WORK/native-$app" -DOpenCL_INCLUDE_DIR="$SDK/include"
  cmake --build "$WORK/native-$app"
  (cd "$WORK/native-$app" && "./$app")
done
cmake -G Ninja -S samples/consumers/joint-clients -B "$WORK/native-joint" -DCLHPP_INCLUDE_DIR="$SDK/include"
cmake --build "$WORK/native-joint"
"$WORK/native-joint/splice"
"$WORK/native-joint/hinge"
```

## Build and run a web application

The [gain CMake file](samples/consumers/gain/CMakeLists.txt) links OpenCL::OpenCL, registers an exact OpenCL source and embeds its bytes. The [joint clients](samples/consumers/joint-clients/CMakeLists.txt) use opencl_transfers_only for applications without kernels. Use the following with `app=gain`, `app=counters`, `app=splice` or `app=hinge`. Serve only the selected output directory on loopback. Stop the server before changing the application.

```sh
app=splice
sample="$app"
case "$app" in splice|hinge) sample=joint-clients ;; esac
web="$WORK/web-$app"
emcmake cmake -G Ninja -S "samples/consumers/$sample" -B "$web" -DOpenCL_DIR="$OpenCL_DIR"
cmake --build "$web" --target "$app"
cat > "$web/index.html" <<'HTML'
<!doctype html><meta charset="utf-8"><title>Local SDK control</title><pre id="log"></pre>
<script>
const write = x => document.getElementById('log').textContent += x + '\n'
var Module = {
  print: write, printErr: write, onAbort: write,
  onOpenCLComplete: (installed, status, clean) => write(JSON.stringify({installed, status, clean}))
}
</script>
HTML
printf '<script src="%s.js"></script>\n' "$app" >> "$web/index.html"
python3 -m http.server 8000 --bind 127.0.0.1 --directory "$web"
```

Visit http://127.0.0.1:8000/. Require the expected application output **and** a final report with installed true, status zero and clean true. Repeat in fresh build directories with `-DOPENCL_WEBGPU_DEBUG=ON`, `-DOPENCL_WEBGPU_LTO=ON` or both for the other archive variants. Keep linked debug builds private because the Emdawn translation unit may contain local paths.

| Client | Expected result |
| --- | --- |
| counters | PASS counters 64 |
| gain | PASS gain 256 |
| splice | 1,536 words, hash ae1b78a5, sdk=0 native or sdk=1 web |
| hinge | 512 words, hash 629e0bc5, discarded=0 native or discarded=2 web |

## Event and map limits

Use one serialized owner. Do not reenter a suspended Wasm invocation. Callbacks must return promptly without submitting work or mutating the runtime. Trigger progress with explicit owner calls such as clFlush or a wait after signaling the host dependencies. Do not assume a background thread, a callback deadline, automatic callback delivery without owner progress or device recovery.

1. Create a user event in the queue's context. Retain a live signaller. Set its status exactly once to CL_COMPLETE or a negative value. An unresolved event cannot lose its last application reference while dependants still need it.
2. Nonblocking linear reads and writes, buffer copies and fills, maps and unmaps, and queue markers and barriers can defer behind a host event. Kernels, tasks, rectangles and migration cannot defer behind an unresolved host dependency. The runtime caps pending reservations and the wait list of a deferred operation at 64 each. A blocked operation that requires the same owner to signal it can return CL_INVALID_OPERATION. Avoid blocking before signaling. Once all required host signals succeed, the serialized owner can advance the queue in order. Blocking linear transfers, rectangular transfers and maps may drive a submitted predecessor to completion. Signaling releases a dependency. It does not certify completion of the device command. Use an event wait or clFinish before consuming asynchronous results.
3. Use nonempty, four-byte-aligned map offsets and lengths within the exact view. Use CL_MAP_READ, CL_MAP_WRITE, both together or CL_MAP_WRITE_INVALIDATE_REGION alone. Honor host-access restrictions. Wait for success before touching a nonblocking map. Write every byte you need to preserve after invalidating a region.
4. Overlapping reads may coexist. Writable overlaps are refused. For conflicting pending transfers on another queue, wait on the transfer itself. A common upstream signal alone cannot order them. Unsubmitted transfers can reserve their entire allocation. Use the original view and exact pointer when unmapping.
5. An accepted unmap consumes the pointer immediately. A deferred unmap holds the range until terminal status. A rejected enqueue leaves an existing valid mapping available to retry. On failed deferred dependencies, discard the affected pointer and edits. Failed waits can return CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST. A queue can report CL_OUT_OF_RESOURCES at finish. Check every return value, drain the queue and release events, views, buffers and contexts. Keep nonblocking transfer memory valid until completion.
6. Use separate application-owned storage for nonblocking linear and rectangular host transfers. If a source or destination range overlaps an SDK map lease, the transfer returns CL_INVALID_OPERATION. This includes interior addresses, even when the transfer uses another queue. Copy data from a ready, readable mapping into application storage before starting an asynchronous write. For an asynchronous read, wait for completion before copying the result into a ready, writable mapping.

## Compiler scope and portability

Declare exact source bytes and an exact options string at build time. POLICY buffers-v1 accepts a bounded OpenCL C 1.2 subset with direct one-dimensional addressing, selected guards, uint operations and proven layouts. Float, float2 and float4 require explicit NUMERICS relaxed-fp32-v1 plus application-specific input and rounding validation. Strict contraction equivalence is unproved. Use empty options or exactly `-cl-kernel-arg-info` for eligible automatic programs. PROFILE twice_v1 is a separate fixed example. An unrecognized source, option or unsupported mapping fails admission.

Use disjoint buffers sized for every dispatched lane. Require declared workgroup sizes, divisible launches and zero global offsets. The [slices example](samples/consumers/slices/CMakeLists.txt) uses an explicit application base argument. Transparent partitioning, unrestricted indirect traversal, arbitrary loops, FP64, images, GL sharing, general atomics, dynamic local memory, profiling and out-of-order queues remain outside this contract.

Apple native controls have exhibited several differences. A root parent-device query could report success without overwriting the destination. Some mutually exclusive host flags were accepted. Single-work-item tasks could report NDRange command type. The port writes the null parent, refuses incompatible host flags and preserves CL_COMMAND_TASK. Extension lookup returns null for the empty catalog. In a separate C++ control on the M1 Max, flushing before signaling an unresolved host dependency stalled. In a second control with early fills, 16 of 32 checked native words remained zero. Use the ordered-write example for the native comparison and signal before entering a potentially blocking operation. Do not infer portable ordering from these observations.

The desktop test matrix covers Safari and Chrome for Testing on an Apple M1 Max, with native Apple OpenCL comparisons. The browsers share the GPU. The examples require WebGPU in a secure context. Each application must establish its own device, memory, lifecycle and numerical limits. There is no support claim for other GPU vendors, a second physical Mac, Windows or Linux.

## Provenance

MANIFEST.json records the source lineage and SHA-256 of each input. Relative to the public alpha.5 source, this preview changes queue and map ownership, readback retirement, version identification and documentation. It adds two transfer-only examples with their CMake project. The source manifest identifies each changed component and retains the public baseline checksums. Automatic compiler admission and numerical policy are unchanged. No native compiler, headers archive, Wasm application, gallery material or historical application is embedded.

Copyright © 2026 Anthony Liot. [MIT](LICENSE) covers project-authored work. Review the [external dependencies](docs/SDK_DEPENDENCIES.json) and [notices](docs/SDK_NOTICES.md). Keep dependency and application license obligations separate. Keep applicable notices with any redistribution.
