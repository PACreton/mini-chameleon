#!/usr/bin/env bash

set -e

BUILD_DIR="build/release-seq-openMP"

cmake -S . -B "$BUILD_DIR" \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -DCMAKE_BUILD_TYPE=Release \
    -DENABLE_STARPU=ON 

cmake --build "$BUILD_DIR" -j "$(nproc)"
