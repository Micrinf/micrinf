#!/bin/bash
# Are the CUDA kernels valid code? Checks names, types and the order of declarations with clang's CUDA mode and the
# stand-in headers in tools/test/cuda-syntax/. Needs no CUDA toolkit and no GPU, and generates no code: nvcc and the kernel
# tests (tools/test/check-cuda.sh) still have to run before a release.
root=$(cd "$(dirname "$0")/../.." && pwd)
kernels=$root/crates/engine/cuda/kernels
# (-U: libstdc++'s <limits> uses __float128 where the compiler announces it, which the GPU side does not have)
# (two translation units: kernels.cu, and muse/muse.cu for Muse Glimmer)
check() {
    clang++ -U__FLOAT128__ -U__SIZEOF_FLOAT128__ -x cuda --cuda-device-only --cuda-gpu-arch=sm_80 -nocudainc -nocudalib -std=c++17 -fsyntax-only \
        -I "$root/tools/test/cuda-syntax" -I "$(dirname "$1")" "$1"
}
check "$kernels/kernels.cu" && check "$kernels/muse/muse.cu" && echo "CUDA kernels: syntax ok"
