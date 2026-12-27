# Native prerequisites for 0.4.0-alpha.6

The tested host is macOS 27.3 on Apple silicon, with Xcode 27.3
(27C47), AppleClang 21.0.0.21000503, Git, Python 3, Node 26.15.0,
CMake 4.5.1 and Ninja 1.13.2. Use a clean native arm64 shell and a
working GPU OpenCL device for hardware acceptance. Rosetta, Intel, Linux
and Windows SDK builds have no acceptance here.

## External tools

Use native Homebrew in its standard Apple silicon location. The three
formula names are `zstd`, `spirv-tools` and `naga-cli`. The evaluated
bottles are zstd 1.6.0, SPIRV-Tools 1.4.363.0 (v2026.4) and naga-cli
31.0.1. See [source revisions and bottle SHA-256](SDK_DEPENDENCIES.json).
On a machine where those versions are available, install them with
`brew install zstd spirv-tools naga-cli`. A moving formula is no guarantee
of an identical executable. Check the installed bytes below. Keep the two
SPIRV-Tools libraries with their executables and the zstd library at its
Homebrew install name. Naga links the platform library and includes Rust
dependencies. No tool executable or upstream archive is in this source archive.

## Build the translators

Use public upstream repositories and an empty directory alongside the
extracted kit. The [clspv build instructions](https://github.com/google/clspv)
use the project's own dependency fetcher. These inputs can require substantial
disk space and build time. Keep the original checkout unchanged.

    export TOOLS="$(mktemp -d ../native.XXXXXXXX)"
    export TOOLS="$(cd "$TOOLS" && pwd -P)"
    git init "$TOOLS/clspv"
    (
      set -e
      cd "$TOOLS/clspv"
      git fetch --depth 1 https://github.com/google/clspv.git 1d4213252ab5a849f9c2749859e0e0bf07db3538
      git checkout --detach FETCH_HEAD
      test "$(git rev-parse HEAD)" = 1d4213252ab5a849f9c2749859e0e0bf07db3538
      python3 utils/fetch_sources.py --shallow
      test "$(git -C third_party/llvm rev-parse HEAD)" = 746f15b85750a8d75912dfd4c88d481cc9d5c6ad
      test "$(git -C third_party/SPIRV-Headers rev-parse HEAD)" = b824a462d4256d720bebb40e78b9eb8f78bbb305
      test "$(git -C third_party/SPIRV-Tools rev-parse HEAD)" = fb7471844504abb16b732dc4fc0837119a32ec24
      cmake -S . -B "$TOOLS/build" -G Ninja -DCMAKE_BUILD_TYPE=Release
      cmake --build "$TOOLS/build" --target clspv clspv-reflection clang --parallel 10
    )
    export PATH="$TOOLS/build/bin:$PATH"
    node tools/check-native.mjs

The verification command checks [seven file hashes](../tools/toolchain.json)
and [three library hashes](../tools/sdk-inputs.mjs), architecture and dynamic
load commands. The translator pair targets macOS 27.3. The CLI and reflection
utility use the same clspv revision. The external SPIRV-Tools used after clspv
differ from the library built into reflection. Use the exact versions of both.
A matching version banner is insufficient. A hash mismatch stops installation.
Report the affected file, tool versions and hash for review. Do not edit a pin
or rely on a tool from another project checkout.

## Emscripten

Follow the [quick start](../README.md) for the upstream arm64 7.0.5
release. The Homebrew 7.0.5-git path remains a separate control. The stable helper checks
[the upstream archive](../tools/stable-sdk.mjs) by SHA-256. It creates a
local configuration, using the current Node executable. No global activation,
emsdk edits or prior caches. The installer checks headers, the upstream
Emdawn port, launcher and driver digests and compiler layout. A different
tool version, build host or set of loaded libraries requires validation.
Independent reproduction on another physical Mac is still open.
