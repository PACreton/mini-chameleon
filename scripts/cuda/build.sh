#!/usr/bin/env bash

set -e

BUILD_DIR="build/release-cuda"

cmake --fresh -S . -B "$BUILD_DIR" \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_FLAGS="-march=haswell" \
    -DCMAKE_CUDA_STANDARD=17 \
    -DCMAKE_IGNORE_PATH="/usr/lib64" \
    -DBLA_VENDOR=OpenBLAS \
    -DENABLE_MPI=OFF \
    -DENABLE_STARPU=OFF \
    -DENABLE_MIPP=OFF \
    -DENABLE_CUDA=ON

cmake --build "$BUILD_DIR" -j "$(nproc)"
