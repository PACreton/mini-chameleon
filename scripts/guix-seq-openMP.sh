#!/usr/bin/env bash

set -eu

if (( $# == 0 )); then
    set -- bash --norc
fi

export LC_ALL=C

exec guix shell --container \
    --preserve='^(OMP_|OPENBLAS_|MKL_|BLIS_|SLURM_|BLOCKSIZE_|LC_ALL$|TERM$)' \
    --symlink=/usr/bin/env=bin/env \
    -D mini-chameleon bash gcc-toolchain@14.3.0 ncurses coreutils \
    -- "$@"