# Rights and third-party notices

Copyright © 2026 Anthony Liot. MIT applies to the project-authored code,
CMake logic, build adapters, tests, documentation and independent
examples identified in MANIFEST.json. Preserve LICENSE with copies.
No contributor or upstream project is represented as endorsing this build.

[Component inventory](SDK_DEPENDENCIES.json) records external inputs. This
kit excludes the third-party implementations, archives or native tools.
Their own terms apply when obtained, used or redistributed. The local install
retains original notices in sdk/licenses. Preserve them and all file notices.

| External material | Where to find the terms |
| --- | --- |
| Khronos [C headers](https://github.com/KhronosGroup/OpenCL-Headers) and [C++ bindings](https://github.com/KhronosGroup/OpenCL-CLHPP) | v2024.10.24, Apache-2.0. OpenCL-Headers.txt and CLHPP.txt. |
| [Dawn and Emdawn](https://github.com/google/dawn) | v20261105.214757. Dawn.txt, Emdawn.txt and WebGPU.txt include Dawn, Emscripten and WebGPU native notices. |
| [Emscripten](https://github.com/emscripten-core/emscripten) and linked system support | MIT or Illinois/NCSA, musl copyright and LLVM runtime terms with exceptions. Preserve Emscripten.txt, musl.txt, libcxx.txt, libcxxabi.txt, compiler-rt.txt and libunwind.txt. |
| [clspv](https://github.com/google/clspv/blob/main/LICENSE) and reflection | Apache-2.0, embedded libclc and other notices. Review upstream AUTHORS, CONTRIBUTORS and [LLVM project licenses](https://github.com/llvm/llvm-project/blob/main/LICENSE.TXT), component exceptions, Unicode, hashing and regex notices. |
| [SPIRV-Tools](https://github.com/KhronosGroup/SPIRV-Tools) and [SPIRV-Headers](https://github.com/KhronosGroup/SPIRV-Headers) | Apache-2.0 for the tools and separate per-file Khronos notices for headers. |
| [Naga](https://github.com/gfx-rs/wgpu), [zstd](https://github.com/facebook/zstd) and host software | Upstream dual-license choices and independent dependency terms. macOS system libraries, Xcode and Apple OpenCL are external prerequisites. |

Compiler output and linked Wasm can contain original application bytes and
code from upstream components. Audit the exact inputs and linked output
before distributing an application. No permission to redistribute a native
tool bundle follows from the project license.

See the [inspector dependencies](../tools/a0/NOTICES.md) for the external Rust crates.
