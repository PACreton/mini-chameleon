#!/usr/bin/env bash

set -e

BUILD_DIR="build/cremi-release-seq"

cmake -S . -B "$BUILD_DIR" \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -DCMAKE_BUILD_TYPE=Release \
    -DENABLE_STARPU=OFF \
    -DENABLE_MPI=OFF \
    -DENABLE_CUDA=OFF

cmake --build "$BUILD_DIR" -j "$(nproc)"
