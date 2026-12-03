#!/bin/sh
# Build llama.cpp for Pascal (sm_60) only.
#
# Three things matter on this hardware:
#   - a single CUDA architecture: adding a second one silently disables the
#     sm_60-specific tuning paths;
#   - NCCL off: two cards have no collective to offload, and if NCCL is found
#     peer access is forced on a board that has none;
#   - the quality gate was calibrated with the -use_fast_math that the CUDA
#     build sets unconditionally, so do not chase it.
set -eu

SRC=${1:-.}
BUILD=${2:-build-sm60}

cmake -B "$BUILD" -S "$SRC" \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES=60 \
    -DGGML_CUDA_NCCL=OFF \
    -DLLAMA_BUILD_SERVER=ON

cmake --build "$BUILD" -j"$(nproc)"

echo "built: $BUILD/bin/llama-server"
echo "run it with: export LD_LIBRARY_PATH=$BUILD/bin"
