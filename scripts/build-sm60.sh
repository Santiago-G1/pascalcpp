#!/bin/sh
# Build llama.cpp for Pascal (sm_60) only.
#
# Two things matter on this hardware:
#   - a single CUDA architecture: adding a second one silently disables the
#     sm_60-specific tuning paths;
#   - no fast-math tricks that change the arithmetic: the quality gate
#     (perplexity) is calibrated on the default.
set -eu

SRC=${1:-.}
BUILD=${2:-build-sm60}

cmake -B "$BUILD" -S "$SRC" \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES=60 \
    -DLLAMA_BUILD_SERVER=ON

cmake --build "$BUILD" -j"$(nproc)"

echo "built: $BUILD/bin/llama-server"
