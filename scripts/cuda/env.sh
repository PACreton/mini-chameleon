#!/usr/bin/env bash

set -eu

if (( $# == 0 )); then
    set -- bash --norc
fi

export LC_ALL=C
export LD_PRELOAD=/usr/lib64/libcuda.so

exec guix shell \
    --pure \
    --preserve='^(LD_PRELOAD$|CUDA_|SLURM_|OMP_|OPENBLAS_|MKL_|BLIS_|BLOCKSIZE$|BLOCKSIZE_|REGISTER_TILING$|LC_ALL$|TERM$)' \
    -D mini-chameleon \
    cuda-toolkit@11.8.0 \
    gcc-toolchain@11.5.0 \
    python \
    bash \
    coreutils \
    ncurses \
    grep \
    -- "$@"
