#!/usr/bin/env bash

set -eu

cd "$(dirname "$0")/../.."

BUILD_DIR="build/release-mpi-omp"

cmake -S . -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -DCMAKE_C_COMPILER="$(command -v mpicc)" \
    -DCMAKE_CXX_COMPILER="$(command -v mpicxx)" \
    -DCMAKE_C_FLAGS="-march=haswell -fopenmp" \
    -DBLA_VENDOR=OpenBLAS \
    -DCMAKE_IGNORE_PATH=/usr/lib64 \
    -DENABLE_MPI=ON \
    -DENABLE_STARPU=OFF \
    -DENABLE_MIPP=OFF \
    -DENABLE_CUDA=OFF "$@"

cmake --build "$BUILD_DIR" --parallel "${JOBS:-4}"
