#!/usr/bin/env bash
# Depuis la racine du projet. Sans argument, ouvrir un shell interactif.
set -eu
if (( $# == 0 )); then # pas d'arguement en ligne de commande aux script, donc par defaut:
    set -- bash --norc
fi
exec guix shell --container \
    --preserve='^(OMP_|OPENBLAS_|MKL_|BLIS_|SLURM_|LC_ALL$)' \
    -D mini-chameleon bash gcc-toolchain ncurses \
    -- "$@"