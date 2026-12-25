#!/usr/bin/env bash
# Campagnes OpenMP du DGEMM. À lancer depuis la racine du projet, dans une
# allocation d'un nœud complet :   bash scripts/campagnes_omp.sh
# Une campagne déjà terminée est ignorée : relancer le script reprend où il s'est arrêté.
set -eu

P=${P:-24}                                # cœurs du nœud (miriel : 2 x 12)
THREADS=${THREADS:-1 2 4 8 12 18 24}
SIZES=${SIZES:-1920 3840}                 # multiples de 24, comme en séquentiel
FORMAT_SIZES=${FORMAT_SIZES:-1024 1536 1920 2048 3072 3840 4096}
TILES=${TILES:-96 192 240 320 384 480}
WEAK_M=${WEAK_M:-1920}
WEAK_N=${WEAK_N:-192}                     # colonnes par thread
WRAPPER=${WRAPPER-scripts/guix-seq-openMP.sh}

campagne() {
    name=$1; shift
    if [[ -f campaigns/$name/dgemm.csv ]]; then
        echo "== $name : déjà faite"
        return
    fi
    echo "== $name"
    python3 scripts/dgemm.py run --name "$name" ${WRAPPER:+--wrapper "$WRAPPER"} \
        --env BLOCKSIZE_MB=128 --env BLOCKSIZE_KB=32 --env BLOCKSIZE_NB=128 "$@"
}
PIN="--env OMP_SCHEDULE=static --omp-places cores --omp-proc-bind close"

# 1. Quelle taille de tuile ?
campagne omp_tile --versions omp-t --sizes $SIZES --threads 1 $P --tile $TILES $PIN

# Meilleure tuile à P threads : moyenne géométrique sur les tailles.
B=$(python3 - "$P" <<'PY'
import csv, math, sys
perf = {}
for r in csv.DictReader(open("campaigns/omp_tile/dgemm.csv")):
    if r["threads"] == sys.argv[1]:
        perf.setdefault(int(r["b"]), []).append(math.log(float(r["mean"])))
print(max(perf, key=lambda b: sum(perf[b])))
PY
)
echo "== Tuile retenue à $P threads : b = $B"

# 2. Column-major ou tuilé ? Même noyau, à 1 thread puis à P threads.
campagne omp_format --versions omp_opt omp-t --sizes $FORMAT_SIZES --threads 1 $P --tile $B $PIN

# 3. Scalabilité forte : taille fixe, de plus en plus de threads.
campagne omp_strong --versions omp omp_opt omp-t --sizes $SIZES --threads $THREADS --tile $B $PIN

# 4. Scalabilité faible : WEAK_N colonnes par thread.
campagne omp_weak --versions omp omp_opt omp-t --M $WEAK_M --N $WEAK_N --K $WEAK_M --weak \
    --threads $THREADS --tile $B $PIN

# 5. Référence vendor multithread. Pas de placement OpenMP ici : la bibliothèque
#    gère elle-même ses threads.
campagne omp_vendor --versions vendor --sizes $SIZES --threads $THREADS --blas-threads 0

echo "== Terminé. Tuile retenue : b = $B"
