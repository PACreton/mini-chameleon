#!/usr/bin/env bash

export LD_PRELOAD=/usr/lib64/libcuda.so

exec guix shell \
    --pure \
    --preserve='^LD_PRELOAD$' \
    -D mini-chameleon \
    cuda-toolkit@11.8.0 \
    gcc-toolchain@11.5.0 \
    bash \
    coreutils \
    ncurses \
    grep \
    -- bash --norc
