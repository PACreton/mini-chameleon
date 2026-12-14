#!/usr/bin/env bash

set -eu

cd "$(dirname "$0")/../.."

exec guix shell \
    --pure \
    --preserve='^(SLURM|OMPI)_' \
    -D mini-chameleon \
    gcc-toolchain \
    openmpi@4.1.6 \
    slurm@23.11.11 \
    openblas \
    ncurses \
    bash \
    coreutils \
    grep \
    inetutils \
    pkg-config \
    -- bash --norc
