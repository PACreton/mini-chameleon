#!/usr/bin/env python3
# PYTHON_ARGCOMPLETE_OK
"""Campagnes DGEMM. Seul plot requiert Matplotlib.

Complétion facultative (Bash ou Zsh, depuis la racine du projet)
  # Installer argcomplete dans le Python qui sert à lancer ce script.
  python3 -m pip install argcomplete
  # Pour Zsh uniquement si compdef n'est pas encore disponible
  # autoload -Uz compinit && compinit
  # Complétion limitée à un raccourci dgemm pour ce projet
  dgemm() { python3 scripts/dgemm.py "$@"; }
  eval "$(register-python-argcomplete dgemm)"
  # Ou, pour python3 scripts/dgemm.py, activation globale de la session
  eval "$(activate-global-python-argcomplete --dest -)"


Sur le cluster depuis la racine du projet, dans une allocation Slurm
  python3 scripts/dgemm.py run --versions seq vendor --sizes 128 256 --name essai
  python3 scripts/dgemm.py run --versions vendor --M 128 256 --N 512 512 --K 256 512 --dry-run

Les listes M/N/K et MB/KB/NB suivent la même règle dans chaque groupe.
Par défaut, on associe les valeurs de même position (listes de même longueur).
Avec --cartesian, les longueurs sont libres et on teste toutes les combinaisons.
  python3 scripts/dgemm.py run --versions vendor --M 128 256 --N 512 --K 256 512 --cartesian --dry-run
Chaque problème est testé avec chaque triplet de blocs pour myseq_blocked.
Les tailles de --sizes restent des tailles de base, avec les formes de --shapes.

Réglage cartésien de myseq_blocked sur le cluster (une seule campagne)
  python3 scripts/dgemm.py run --wrapper scripts/guix-seq.sh --name tune_nn --versions myseq_blocked --sizes 768 1500 --cartesian --MB 64 128 256 --KB 32 64 128 --NB 32 64 128
  python3 scripts/dgemm.py run --wrapper scripts/guix-seq.sh --name compare_nn --versions myseq_adaptive myseq_blocked vendor --sizes 256 512 1000 1280 1792 2048 --best-from tune_nn
  Score = 100 fois la moyenne géométrique des débits relatifs au meilleur bloc
  de chaque cas. Tous les problèmes ont le même poids. Un seul triplet est
  choisi pour la comparaison. Les autres versions sont mesurées une seule
  fois par problème. Pour une reprise, répéter le premier appel avec --resume
  dans la même allocation, en gardant le binaire et l'environnement inchangés.

Sur la machine locale, après adaptation du chemin distant si nécessaire
  python3 scripts/dgemm.py fetch --name essai --remote plafrim:proj-HPC/mini-chameleon
  python3 scripts/dgemm.py fetch --name tune_nn
  python3 scripts/dgemm.py plot --name tune_nn --kind bar --x MB --group KB --facet NB n --save-as blocks
  python3 scripts/dgemm.py plot --name essai --columns
  python3 scripts/dgemm.py plot --name essai --kind line --x n --y mean --group version

CSV déjà disponible sur la machine locale
  python3 scripts/dgemm.py plot --csv dgemm.csv --x M N K --group version --values
  python3 scripts/dgemm.py plot --csv dgemm.csv --x M --filter N=1024 --filter K=1024
"""
import math
import hashlib
import random
import tempfile
import argparse
import csv
from itertools import product
import os
from pathlib import Path
import re
import shlex
import json
import statistics
import subprocess
import sys

DEFAULT_SIZES = [256, 512, 1280, 1792, 2048]
# Versions en format tuilé. Seules celles-ci reçoivent -b (défaut de perf_dgemm : 320).
TILED = ("omp-t", "mpi", "starpu")
DEFAULT_TILE = 320
RATE = re.compile(r'([+-]?(?:\d+(?:[.,]\d*)?|[.,]\d+)(?:[eE][+-]?\d+)?)\s*GFlops?(?:/s)?\b', re.I)
CSV = "dgemm.csv"
DEFAULT_OUT = Path.home() / "mini-chameleon" / "plots"
TRANS = ("NN", "NT", "TN", "TT")
REPORTED_TRANS = re.compile(
    r"\btA\s*=\s*(?:Cblas)?(NoTrans|Trans|N|T)\b[^\n]*?"
    r"\btB\s*=\s*(?:Cblas)?(NoTrans|Trans|N|T)\b", re.I)


def trans_flags(case):
    # perf_dgemm utilise deux interrupteurs indépendants, sans valeur.
    return [flag for flag, op in zip(("-A", "-B"), case) if op == "T"]


def check_trans(out, case, call, required):
    actual = {(a[0] + b[0]).upper() for a, b in REPORTED_TRANS.findall(out)}
    if not actual and not required:
        return
    if actual != {case}:
        seen = ", ".join(sorted(actual)) or "tA/tB absents ou illisibles"
        sys.exit(f"{shlex.join(call)}\nCas demandé {case}, sortie obtenue {seen}.\n{out}")


BLAS = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")
BLOCK_KEYS = ("BLOCKSIZE_MB", "BLOCKSIZE_KB", "BLOCKSIZE_NB")
TRACK = ("OMP_NUM_THREADS", "OMP_PROC_BIND", "OMP_PLACES", "OMP_DYNAMIC",
         *BLAS, "OMPI_MCA_pml", "OMPI_MCA_btl", "OMPI_MCA_mtl", "UCX_TLS", "FI_PROVIDER",
         *BLOCK_KEYS)
PROBE = """
import os, socket, sys, json
exe = sys.argv[1]
print(json.dumps(dict(host=socket.gethostname(), task=os.getenv("SLURM_PROCID"),
    cpus=sorted(os.sched_getaffinity(0)), executable=os.access(exe, os.X_OK),
    env={k:os.getenv(k) for k in sys.argv[2:]})), flush=True)
"""


# Le conteneur séquentiel contient Bash, sans dépendance à Python.
WRAPPED_PROBE = r"""
set -eu
exe=$1
shift
mask=unknown
if [[ -r /proc/self/status ]]; then
    while read -r field value; do
        if [[ $field == Cpus_allowed_list: ]]; then mask=$value; break; fi
    done < /proc/self/status
fi
printf 'Hôte=%s tâche=%s CPU=%s Guix=%s\n' "${SLURMD_NODENAME:-$HOSTNAME}" "${SLURM_PROCID:-?}" "$mask" "${GUIX_ENVIRONMENT:-absent}"
[[ -x $exe ]] || { echo "Exécutable inaccessible : $exe" >&2; exit 1; }
while (( $# )); do
    key=$1
    expected=$2
    shift 2
    [[ ${!key+x} && ${!key} == "$expected" ]] || {
        echo "Variable absente ou modifiée : $key. Vérifier --preserve." >&2
        exit 1
    }
    printf '%s=%s\n' "$key" "$expected"
done
printf 'DGEMM_HOST=%s\n' "${SLURMD_NODENAME:-$HOSTNAME}"
"""


def check_wrapped(a, cmd, env, settings):
    pairs = [item for pair in settings.items() for item in pair]
    probe = cmd + ["bash", "--norc", "-c", WRAPPED_PROBE, "probe", str(a.exe), *pairs]
    result = subprocess.run(probe, env=env, stdout=subprocess.PIPE, text=True)
    print(result.stdout, end="", flush=True)
    hosts = re.findall(r"DGEMM_HOST=([^\s]+)", result.stdout)
    if result.returncode or len(hosts) != a.ntasks:
        sys.exit("Diagnostic du wrapper en échec. Aucun benchmark lancé.")
    return ",".join(sorted(set(hosts)))


def launch(a, threads):
    # La copie conserve le profil Guix et les variables réseau sans modifier le shell.
    env = os.environ.copy()
    for key in a.unset:
        env.pop(key, None)
    env.update(a.overrides)
    env.update(LC_ALL="C", OMP_NUM_THREADS=str(threads))
    env.setdefault("OMP_DYNAMIC", "FALSE")
    if a.omp_places:
        env["OMP_PLACES"] = a.omp_places
    if a.omp_proc_bind:
        env["OMP_PROC_BIND"] = a.omp_proc_bind
    blas = a.blas_threads or threads  # 0 : autant de threads BLAS que --threads
    for key in BLAS:
        env[key] = str(blas)
    cpus = a.cpus_per_task or max(threads, blas)
    cmd = ["srun", f"--nodes={a.nodes}", f"--ntasks={a.ntasks}",
           f"--cpus-per-task={cpus}", f"--cpu-bind={a.cpu_bind}", "--export=ALL"]
    if a.mpi:
        cmd.append("--mpi=" + a.mpi)
    if a.wrapper:
        cmd.extend(["bash", str(a.wrapper)])
    return cmd, env, cpus


MATRIX_DIMS = ("M", "N", "K")
BLOCK_DIMS = ("MB", "KB", "NB")


def validate_axes(a, names):
    """Valider les listes avant le premier srun, sans développer le produit."""
    axes = [getattr(a, name) for name in names]
    flags = ", ".join("--" + name for name in names)
    if not all(axes):
        raise ValueError(f"Fournir ensemble {flags}.")
    if any(min(axis) <= 0 for axis in axes):
        raise ValueError(f"Valeurs strictement positives requises pour {flags}.")
    if a.cartesian:
        for name, axis in zip(names, axes):
            if len(set(axis)) != len(axis):
                raise ValueError(f"Valeur répétée dans --{name} avec --cartesian.")
    else:
        if len(set(map(len, axes))) != 1:
            raise ValueError(f"Listes de même longueur requises pour {flags}. "
                             "Ajouter --cartesian pour tester toutes les combinaisons.")
        if len(set(zip(*axes))) != len(axes[0]):
            raise ValueError(f"Triplet répété dans {flags}.")


def triplets(a, names):
    axes = [getattr(a, name) for name in names]
    return product(*axes) if a.cartesian else zip(*axes)


def cases(a):
    if a.M is not None:
        for triplet in triplets(a, MATRIX_DIMS):
            yield 1, triplet
    else:
        for size in a.sizes:
            for shape in a.shapes:
                yield size, tuple(size * x for x in shape)


# ----- Cache blocking : une grille, une campagne, un CSV -----

def best_from(name):
    """Relire le meilleur triplet sur la machine de lancement."""
    if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", name):
        raise ValueError("Nom de campagne invalide pour --best-from.")
    path = Path("campaigns") / name / CSV
    fields, rows = read_results(path, [])
    if not set((*BLOCK_DIMS, "rank", "version")).issubset(fields):
        raise ValueError(f"{path} ne contient pas de classement de blocs.")
    best = {tuple(int(r[k]) for k in BLOCK_DIMS) for r in rows
            if r["version"] == "myseq_blocked" and r["rank"] == "1"}
    if len(best) != 1 or min(next(iter(best))) < 1:
        raise ValueError(f"Triplet de rang 1 absent ou ambigu dans {path}.")
    return best.pop()


def block_grid(a):
    dims = [a.MB, a.KB, a.NB]
    if not any(dims) and a.best_from is None:
        return []
    if set(BLOCK_KEYS).intersection((*a.overrides, *a.unset)):
        raise ValueError("Ne pas combiner les options de blocs avec --env/--unset BLOCKSIZE_*.")
    if not a.check_env and "myseq_blocked" not in a.versions:
        raise ValueError("Inclure myseq_blocked dans --versions pour les options de blocs.")
    if a.best_from is not None:
        if any(dims):
            raise ValueError("--best-from remplace --MB, --KB et --NB.")
        best = best_from(a.best_from)
        print(f"Campagne {a.best_from} : MB={best[0]}, KB={best[1]}, NB={best[2]}")
        return [best]
    validate_axes(a, BLOCK_DIMS)
    return list(triplets(a, BLOCK_DIMS))


def rank_blocks(rows):
    """Même poids pour chaque problème. Une seule note globale par triplet."""
    values = {}
    peaks = {}
    for row in rows:
        if row["version"] != "myseq_blocked":
            continue
        block = tuple(int(row[k]) for k in BLOCK_DIMS)
        case = tuple(row[k] for k in ("n", "M", "N", "K", "threads", "transA", "transB"))
        p = number(row["mean"], "mean")
        per_case = values.setdefault(block, {})
        if p <= 0 or case in per_case:
            raise ValueError("Mesure invalide ou dupliquée pour le classement.")
        per_case[case] = p
        peaks[case] = max(peaks.get(case, 0), p)
    scores = {}
    for block, data in values.items():
        if data.keys() != peaks.keys():
            raise ValueError("Grille de mesures incomplète.")
        # Moyenne géométrique des performances relatives à la meilleure du cas.
        scores[block] = 100 * math.exp(statistics.mean(
            math.log(data[k] / peaks[k]) for k in peaks))
    order = sorted(scores, key=lambda b: (-scores[b], b))
    ranks = {block: i for i, block in enumerate(order, 1)}
    print("Rang    MB    KB    NB    Score / 100")
    for mb, kb, nb in order:
        block = (mb, kb, nb)
        print(f"{ranks[block]:4} {mb:5} {kb:5} {nb:5}    {scores[block]:7.3f}")
    for row in rows:
        if row["version"] == "myseq_blocked":
            block = tuple(int(row[k]) for k in BLOCK_DIMS)
            row.update(rank=ranks[block], score=scores[block])


def prepare_step(a, threads, block):
    """Préparer et vérifier le même environnement que celui des mesures."""
    cmd, env, cpus = launch(a, threads)
    if block:
        env.update(zip(BLOCK_KEYS, map(str, block)))
    elif a.blocks:
        # Les témoins ne doivent pas hériter des blocs exportés dans le shell.
        for key in BLOCK_KEYS:
            env.pop(key, None)
    keys = TRACK if not a.wrapper else (*TRACK[:7], *a.overrides)
    if block:
        keys = (*keys, *BLOCK_KEYS)
    settings = {k: env[k] for k in keys if k in env and k in TRACK}
    print(shlex.join(cmd), settings, flush=True)
    if a.dry_run:
        hosts = "simulation"
    elif a.wrapper:
        hosts = check_wrapped(a, cmd, env, settings)
    else:
        probe = cmd + [sys.executable, "-c", PROBE, str(a.exe), *TRACK,
                       "SLURM_JOB_ID", "SLURM_CPUS_PER_TASK", "GUIX_ENVIRONMENT"]
        raw = subprocess.check_output(probe, env=env, text=True)
        tasks = [json.loads(line[line.index("{"):]) for line in raw.splitlines() if "{" in line]
        if len(tasks) != a.ntasks:
            sys.exit("Nombre de tâches inattendu pendant la vérification.\n" + raw)
        for task in tasks:
            print(task, flush=True)
            if not task["executable"] or any(task["env"][k] != v for k,v in settings.items()):
                sys.exit("Vérifier le chemin partagé et les variables reçues sur ce nœud.")
        hosts = ",".join(sorted({task["host"] for task in tasks}))
    return cmd, env, cpus, hosts, settings


def plan(a):
    # Une seule exécution des témoins, quel que soit le nombre de triplets.
    blocks = list(a.blocks)
    if a.cartesian and len(blocks) > 1:
        random.Random(42).shuffle(blocks)
    for size, (m, n, k) in cases(a):
        for t, case, v in product(a.threads, a.trans or ["NN"], a.versions):
            cols = n * t if a.weak else n  # scalabilité faible : N colonnes par thread
            for tile in (a.tile or [DEFAULT_TILE]) if v in TILED else [None]:
                for block in (blocks if v == "myseq_blocked" and blocks else [None]):
                    yield size, m, cols, k, t, case, v, block, tile


def bench(a):
    dest = a.campaign / CSV
    if not a.dry_run and not os.getenv("SLURM_JOB_ID"):
        sys.exit("Allocation absente. Vérifier SLURM_JOB_ID dans le shell de lancement.")
    if not a.dry_run and not os.access(a.exe, os.X_OK):
        sys.exit(f"Exécutable absent ou non exécutable : {a.exe}. Vérifier --exe.")
    if a.wrapper:
        for key in a.overrides.keys() - set(TRACK):
            print(f"{key} est transmis au wrapper, sans contrôle de sa valeur dans le conteneur.")
    if a.check_env:
        for t, block in product(a.threads, a.blocks or [None]):
            prepare_step(a, t, block)
        return

    count = a.iters + a.warmup
    sweep = len(a.blocks) > 1
    if a.M is None:
        problems = len(a.sizes) * len(a.shapes)
    elif a.cartesian:
        problems = len(a.M) * len(a.N) * len(a.K)
    else:
        problems = len(a.M)
    # Les témoins sont indépendants des paramètres de blocage.
    calls = problems * len(a.threads) * len(a.trans or ["NN"]) * (
        len(a.versions) + max(0, len(a.blocks) - 1)
        + sum(v in TILED for v in a.versions) * max(0, len(a.tile or []) - 1))
    if a.M is not None or a.blocks:
        summary = ["Produit cartésien" if a.cartesian else "Association par position",
                   f"Problèmes (M, N, K) = {problems}"]
        if a.blocks:
            summary.append(f"Triplets de blocs (MB, KB, NB) = {len(a.blocks)}")
        summary.append(f"Appels à perf_dgemm = {calls}")
        print(" | ".join(summary), flush=True)
    fields = ("host n M N K version mean stdev warmup threads cpus_per_task nodes ntasks "
              "cpu_bind mpi job exe wrapper environment explicit transA transB b").split()
    if a.blocks:
        fields.extend((*BLOCK_DIMS, "rank", "score"))
    fields.extend(f"run{i+1}" for i in range(a.iters))

    # Un seul fichier de travail par campagne. La reprise conserve les lignes complètes.
    tmp = dest.with_suffix("." + os.getenv("SLURM_JOB_ID", "dry") + ".part")
    done = 0
    if not a.dry_run:
        dest.parent.mkdir(parents=True, exist_ok=True)
    if not a.dry_run and not sweep and tmp.with_suffix(".resume").exists():
        raise ValueError("Grille interrompue sous ce nom. Choisir un autre --name pour cette mesure.")
    if sweep:
        if not a.dry_run:
            # La signature identifie le protocole sans stocker les valeurs de --env en clair.
            # La liste des blocs est déjà incluse. Conserver la compatibilité des
            # anciennes grilles --sizes lors de la reprise avec --cartesian.
            params = {k: v for k, v in vars(a).items() if k not in ("resume", "cartesian")}
            if a.cartesian and a.M is not None:
                params["cartesian"] = True
            signature = hashlib.sha256(json.dumps(params, sort_keys=True, default=str).encode()).hexdigest()
            meta = tmp.with_suffix(".resume")
            if a.resume:
                if not tmp.is_file() or not meta.is_file() or meta.read_text() != signature:
                    raise ValueError("Reprise impossible. Vérifier le nom, les options et l'allocation.")
                with tmp.open(newline="") as stream:
                    old = csv.DictReader(stream, strict=True)
                    if old.fieldnames != fields:
                        raise ValueError("Format du CSV partiel incompatible.")
                    for r in old:
                        if None in r or None in r.values():
                            raise ValueError("Ligne incomplète dans le CSV partiel.")
                        done += 1
                print(f"Reprise après {done} mesures terminées.")
            elif tmp.exists():
                raise ValueError("Campagne interrompue. Ajouter --resume ou choisir un autre --name.")
            else:
                meta.write_text(signature)

    # Un diagnostic par paire (threads, blocs), à la première utilisation.
    configs = {}
    mode = "a" if a.resume else "w"
    with (open(os.devnull, "w") if a.dry_run else tmp.open(mode, newline="")) as f:
        writer = csv.writer(f)
        if not a.resume:
            writer.writerow(fields)
            f.flush()
        for index, (size, m, n, k, t, case, v, block, tile) in enumerate(plan(a)):
            if index < done:
                continue
            if (t, block) not in configs:
                configs[t, block] = prepare_step(a, t, block)
            cmd, env, cpus, hosts, settings = configs[t, block]
            call = cmd + [str(a.exe), "-v", v, "-i", str(count),
                          "-M", str(m), "-N", str(n), "-K", str(k), *trans_flags(case),
                          *(["-b", str(tile)] if tile else [])]
            if a.dry_run:
                extra = [f"{k}={env[k]}" for k in BLOCK_KEYS] if block else []
                print(shlex.join(extra + call))
                continue
            out = subprocess.check_output(call, text=True, env=env)
            if re.search(r"not[ _-]+implemented", out, re.I):
                sys.exit(f"{v} ne prend pas en charge le cas {case}.\n{out}")
            check_trans(out, case, call, required=a.trans is not None)
            rates = [float(x.replace(",", ".")) for x in RATE.findall(out)]
            if len(rates) != count or any(not math.isfinite(x) or x <= 0 for x in rates) or "FAIL" in out:
                sys.exit(f"{shlex.join(call)}\nAttendu : {count} mesures au total "
                         "(un seul rang doit afficher les performances).\n" + out)
            warm, values = rates[:a.warmup], rates[a.warmup:]
            avg = statistics.mean(values)
            row = [hosts, size, m, n, k, v, avg, statistics.stdev(values),
                   warm[0] if len(warm)==1 else json.dumps(warm),
                   t, cpus, a.nodes, a.ntasks, a.cpu_bind, a.mpi, env["SLURM_JOB_ID"],
                   a.exe, a.wrapper or "", json.dumps(settings), int(a.M is not None), *case, tile or ""]
            if a.blocks:
                row.extend([*(block or ("", "", "")), "", ""])
            writer.writerow(row + values)
            f.flush()
            label = f" MB/KB/NB={block}" if block else f" b={tile}" if tile else ""
            print(f"{v} {case} {m}×{n}×{k} OMP={t}{label} : {avg:.3f} GFLOP/s", flush=True)
    if a.dry_run:
        return
    if sweep:
        _, rows = read_results(tmp, [])
        if len(rows) != calls:
            raise ValueError("Nombre de mesures incorrect pour le classement.")
        rank_blocks(rows)
        ranked = tmp.with_suffix(".ranked")
        with ranked.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        if a.name:
            os.link(ranked, dest)
            ranked.unlink()
        else:
            ranked.replace(dest)
        meta.unlink()
        tmp.unlink()
    elif a.name:
        os.link(tmp, dest)
        tmp.unlink()
    else:
        tmp.replace(dest)
    print(dest)


# ----- Transfert : aucune dépendance à Matplotlib sur PlaFRIM -----


def fetch_csv(args):
    folder = args.out.expanduser() / (args.name or "")
    folder.mkdir(parents=True, exist_ok=True)
    source = args.remote.rstrip("/") + "/" + str(args.campaign / CSV)
    target = folder / CSV
    # Une copie interrompue ne doit pas écraser le dernier CSV complet.
    with tempfile.TemporaryDirectory(dir=str(folder)) as tmp:
        partial = Path(tmp) / CSV
        subprocess.run(["scp", "--", source, str(partial)], check=True)
        partial.replace(target)
    print(target)


# ----- Lecture et sélection des résultats locaux -----


def read_results(path, filters):
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f, strict=True)
        fields = reader.fieldnames or []
        if not fields or len(fields) != len(set(fields)):
            raise ValueError("En-tête CSV absent ou noms de colonnes en double.")
        rows = list(reader)
    if any(None in r or None in r.values() for r in rows):
        raise ValueError("Une ligne du CSV ne contient pas le bon nombre de champs.")
    if not rows:
        raise ValueError("Le CSV ne contient aucune mesure.")
    for expr in filters:
        name, sep, values = expr.partition("=")
        if not sep or name not in fields:
            raise ValueError(f"Filtre invalide {expr!r}. Utiliser COL=V1,V2 et vérifier --columns.")
        allowed = {v.strip() for v in values.split(",")}
        rows = [r for r in rows if r[name] in allowed]
        if not rows:
            raise ValueError(f"Aucune mesure après le filtre {expr!r}.")
    return fields, rows


def number(value, field):
    try:
        x = float(value)
        if math.isfinite(x):
            return x
    except ValueError:
        pass
    raise ValueError(f"{field} doit être numérique et fini. Valeur lue {value!r}.")


def choose_axes(args, fields, rows):
    """Les options explicites ont priorité sur les suggestions DGEMM."""
    def varies(col):
        return col in fields and any(r[col] != rows[0][col] for r in rows)

    dims = [k for k in "MNK" if k in fields]
    changing = [k for k in dims if varies(k)]
    x = args.x
    if not x:
        if varies("n") and rows[0].get("explicit") != "1":
            x = ["n"]
        elif len(changing) == 1:
            x = changing
        elif not changing and varies("threads"):
            x = ["threads"]
        elif dims:
            x = dims
        else:
            raise ValueError("Préciser --x COL. Utiliser --columns pour voir les choix.")

    # Pour les campagnes --sizes, retrouver les formes passées à --shapes.
    if x == ["n"] and "n" in fields and len(dims) == 3 and "shape" not in fields:
        for r in rows:
            base = number(r["n"], "n")
            if base <= 0:
                raise ValueError("La taille de base n doit être positive.")
            r["shape"] = " × ".join(f"{number(r[c], c) / base:g}n" for c in dims)
        fields = fields + ["shape"]

    facet = args.facet
    if facet is None:
        candidates = ["transA", "transB"]
        if x == ["n"] and rows[0].get("explicit") != "1":
            candidates.append("shape")
        if x == ["threads"] and changing:
            candidates += dims
        facet = [c for c in candidates if varies(c) and c not in x + (args.group or [])]
    group = args.group
    if group is None:
        group = [c for c in ("version", "threads") if c in fields and c not in x + facet
                 and (c == "version" or varies(c))]

    keys = x + group + facet
    for col in keys + [args.y] + ([args.error] if args.error else []):
        if col not in fields:
            raise ValueError(f"Colonne inconnue {col!r}. Voir --columns (respecter la casse de n et N).")
    if len(set(keys)) != len(keys):
        raise ValueError("Choisir des colonnes distinctes pour --x, --group et --facet.")
    return x, group, facet


def used_blocks(version, only_nn):
    """Blocs réellement utilisés. En NN, le noyau 8x6 MK de omp_opt et omp-t ignore NB."""
    if version == "myseq_blocked":
        return BLOCK_DIMS
    if version in ("omp_opt", "omp-t"):
        return ("MB", "KB") if only_nn else BLOCK_DIMS
    return ()


def version_label(row, shown=(), only_nn=False):
    """Seules les tailles enregistrées dans le CSV font foi.

    shown : colonnes déjà visibles sur la figure (axe, série ou panneau).
    """
    version = row["version"]
    try:
        env = json.loads(row.get("environment") or "{}")
    except (ValueError, TypeError):
        env = {}
    if not isinstance(env, dict):
        env = {}
    values = [("b", row.get("b"))] if version in TILED else []
    values += [(dim, env.get("BLOCKSIZE_" + dim)) for dim in used_blocks(version, only_nn)]
    sizes = [f"{dim}={value}" for dim, value in values
             if dim not in shown and re.fullmatch(r"[1-9][0-9]*", str(value or "").strip())]
    return f"{version} ({', '.join(sizes)})" if sizes else version


def make_panels(rows, x, group, facet, args):
    """Un panneau contient des séries, chacune associe un X à un couple (Y, erreur)."""
    panels = {}
    shown = x + group + facet
    only_nn = all(r.get("transA", "N") == r.get("transB", "N") == "N" for r in rows)
    for r in rows:
        panel = tuple(r[c] for c in facet)
        # Garder le nom brut pour les filtres et séparer les blocages distincts.
        series = tuple(version_label(r, shown, only_nn) if c == "version" else r[c] for c in group)
        key = tuple(r[c] for c in x)
        points = panels.setdefault(panel, {}).setdefault(series, {})
        if key in points:
            raise ValueError(
                f"Plusieurs mesures pour X={key}, série={series}, panneau={panel}. "
                "Préciser --filter, --group, --facet ou ajouter une colonne à --x. "
                "Aucune moyenne implicite.")
        y = number(r[args.y], args.y)
        err = number(r[args.error], args.error) if args.error else 0
        if err < 0:
            raise ValueError(f"Barre d'erreur négative pour X={key}.")
        points[key] = (y, err)
    return panels


# ----- Tracé : chaque triplet explicite peut devenir une graduation -----


def x_positions(keys, x, args):
    # Une abscisse numérique respecte les distances. Un triplet garde l'ordre
    # du CSV et représente une catégorie, même lorsque chaque champ est entier.
    numeric = len(x) == 1
    if numeric:
        try:
            values = {k: number(k[0], x[0]) for k in keys}
        except ValueError:
            numeric = False
        else:
            keys = sorted(keys, key=values.get)
            if len(set(values.values())) < len(keys):
                raise ValueError("Valeurs X identiques avec des écritures différentes.")
    if args.xscale == "log2" and (not numeric or args.kind == "bar" or min(values.values()) <= 0):
        raise ValueError("Échelle log2 réservée aux courbes ou points avec un X numérique positif.")
    if numeric and args.kind != "bar":
        return keys, values
    return keys, {key: i for i, key in enumerate(keys)}


def plot_label(field):
    """English display names only. CSV keys and user-supplied values stay unchanged."""
    run = re.fullmatch(r"run([0-9]+)", field)
    if run:
        return f"Run {run[1]}"
    return {
        "version": "Implementation", "n": "Base size n", "b": "Tile size b", "shape": "Matrix shape",
        "rank": "Rank", "score": "Relative score (out of 100)",
        "mean": "Mean performance", "stdev": "Standard deviation",
        "warmup": "Warm-up performance", "threads": "OpenMP threads",
        "ntasks": "Slurm tasks", "nodes": "Nodes", "cpus_per_task": "CPUs per task",
        "cpu_bind": "CPU binding", "mpi": "MPI", "host": "Host", "job": "Job ID",
        "exe": "Executable", "wrapper": "Wrapper", "environment": "Environment",
        "explicit": "Explicit dimensions",
    }.get(field, field)


def label_for(names, values):
    return " · ".join(v if k == "version" else f"{plot_label(k)} = {v}"
                      for k, v in zip(names, values))


def separate_panels(fig, axes, renderer):
    """Séparateurs dans les espaces libres entre panneaux, titres et axes compris."""
    from matplotlib.lines import Line2D

    boxes = {ax: ax.get_tightbbox(renderer).transformed(fig.transFigure.inverted())
             for ax in fig.axes}
    for groups, vertical in ((axes.T, True), (axes, False)):
        for before, after in zip(groups, groups[1:]):
            if vertical:
                mid = (max(boxes[a].x1 for a in before if a in boxes) +
                       min(boxes[a].x0 for a in after if a in boxes)) / 2
                xx = [mid, mid]
                yy = [min(b.y0 for b in boxes.values()), max(b.y1 for b in boxes.values())]
            else:
                mid = (min(boxes[a].y0 for a in before if a in boxes) +
                       max(boxes[a].y1 for a in after if a in boxes)) / 2
                xx = [min(b.x0 for b in boxes.values()), max(b.x1 for b in boxes.values())]
                yy = [mid, mid]
            fig.add_artist(Line2D(xx, yy, transform=fig.transFigure, color="#C8D4E1", lw=1.1))


def draw_values(ax, marks, renderer):
    """Placer les valeurs après mise en page, sans changer les coordonnées mesurées."""
    from collections import namedtuple
    from matplotlib.font_manager import FontProperties
    from matplotlib.transforms import Bbox

    Label = namedtuple("Label", "order top bottom text width color")
    font = FontProperties(size=9, weight="bold")
    pt = renderer.points_to_pixels(1)
    columns = {}
    obstacles = [bar.get_window_extent(renderer) for bar in ax.patches]
    curves = [line.get_path().transformed(line.get_transform())
              for line in ax.lines if line.get_linestyle() != "None"]
    for i, (u, v, err, color) in enumerate(marks):
        label = f"{v:.2f}"
        width = renderer.get_text_width_height_descent(label, font, False)[0]
        x, y = ax.transData.transform((u, v + err))
        low = ax.transData.transform((u, v - err))[1]
        columns.setdefault(x, []).append(Label(i, y, low, label, width, color))
        obstacles.append(Bbox.from_extents(x-5*pt, low-5*pt, x+5*pt, y+5*pt))

    def free_slot(left, width, high, low):
        """Chercher au plus près des points, en restant dans le cadre du tracé."""
        if width > ax.bbox.width:
            return None
        for distance in range(13, 75, 3):
            for cy in (high + distance*pt, low - distance*pt):
                box = Bbox.from_extents(left-pt, cy-7.6*pt, left+width+pt, cy+7.6*pt)
                if box.y0 < ax.bbox.y0 or box.y1 > ax.bbox.y1:
                    continue
                if any(box.overlaps(b) for b in obstacles):
                    continue
                if any(line.intersects_bbox(box, filled=False) for line in curves):
                    continue
                obstacles.append(box)
                return cy
        return None

    skipped = 0
    for x, items in sorted(columns.items()):
        # Voisins proches à la même abscisse : conserver l'ordre de la légende.
        groups = []
        high = -math.inf
        for item in sorted(items, key=lambda a: a.bottom):
            if item.bottom - high > 26*pt:
                groups.append([])
                high = item.top
            groups[-1].append(item)
            high = max(high, item.top)

        for group in reversed(groups):
            group.sort(key=lambda a: a.order)
            gap = 4.5 * pt
            width = sum(a.width for a in group) + gap * (len(group)-1)
            high, low = max(a.top for a in group), min(a.bottom for a in group)
            left = max(ax.bbox.x0, min(x-width/2, ax.bbox.x1-width))
            center = free_slot(left, width, high, low)
            if center is None:
                skipped += len(group)
                continue
            for item in group:
                xy = ax.transAxes.inverted().transform((left+item.width/2, center))
                ax.text(*xy, item.text, transform=ax.transAxes, ha="center", va="center",
                        fontproperties=font, color=item.color, zorder=4,
                        bbox=dict(facecolor="white", edgecolor="none", pad=.6))
                left += item.width + gap
    if skipped:
        print(f"{skipped} étiquette(s) trop proches pour être affichées. "
              "Toutes les mesures sont tracées.", file=sys.stderr)


def draw_panel(ax, data, series_order, x, args):
    marks = []
    keys = list(dict.fromkeys(k for points in data.values() for k in points))
    keys, pos = x_positions(keys, x, args)
    if args.xscale == "log2":
        ax.set_xscale("log", base=2)
    palette = ("#1467AC", "#D35424", "#00816E", "#7448A2", "#B72B67", "#706432")
    width = (0.86 if args.values else 0.78) / len(series_order)
    for i, series in enumerate(series_order):
        if series not in data:
            continue
        points = data[series]
        line_keys = [k for k in keys if k in points]
        xx = [pos[k] for k in line_keys]
        yy, err = zip(*(points[k] for k in line_keys))
        color = palette[i % len(palette)]
        style = dict(label=label_for(args.group, series), color=color)
        if args.kind == "bar":
            xx = [u + (i - (len(series_order)-1) / 2) * width for u in xx]
            ax.bar(xx, yy, width=width * .93, zorder=2, **style)
        else:
            ls = "none" if args.kind == "scatter" else ("--" if "vendor" in series else "-")
            # Le cercle reste visible autour du carré si les deux courbes coïncident.
            ax.plot(xx, yy, marker="osD^vP*X"[i % 8], markersize=(9, 5.8, 7, 7)[i % 4],
                    markeredgecolor="white", markeredgewidth=1, linewidth=2.2,
                    linestyle=ls, zorder=3, **style)
        if args.error:
            ax.errorbar(xx, yy, yerr=err, fmt="none", ecolor=color,
                        elinewidth=1.3, capsize=4, capthick=1.3, zorder=2.5)
        if args.values:
            marks.extend((u, v, e, color) for u, v, e in zip(xx, yy, err))

    # Limiter la densité des graduations sans retirer de mesures.
    labels = [" × ".join(k) for k in keys]
    step = max(1, math.ceil(len(keys) / (7 if len(x) > 1 else 12)))
    indices = sorted(set(range(0, len(keys), step)) | {len(keys)-1})
    ax.set_xticks([pos[keys[i]] for i in indices])
    ax.set_xticklabels([labels[i] for i in indices])
    ax.minorticks_off()
    xlabel = " × ".join(plot_label(field) for field in x)
    ax.set_xlabel("Requested OpenMP threads" if x == ["threads"] else xlabel, labelpad=10)
    xpad = .145 if args.values or len(keys) <= 4 else .07
    ax.margins(x=.04 if args.kind == "bar" else xpad, y=.15)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DFE6EF", linewidth=.8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0, pad=9, colors="#32475D")
    ax.tick_params(axis="x", labelsize=9)
    return marks


def panel_header(ax, group, title):
    """Réserver la hauteur réelle de la légende, notamment avec MB, KB et NB."""
    pad = 10
    if group:
        renderer = ax.figure.canvas.get_renderer()
        # Matplotlib remplit les légendes colonne par colonne. Conserver l'ordre
        # de lecture gauche-droite, comme pour les groupes de valeurs.
        handles, labels = ax.get_legend_handles_labels()
        for cols in range(min(len(labels), 5), 0, -1):
            order = [i for j in range(cols) for i in range(j, len(labels), cols)]
            legend = ax.legend([handles[i] for i in order], [labels[i] for i in order],
                               loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=cols,
                               columnspacing=1.5, handlelength=2, frameon=False, fontsize=9)
            rect = legend.get_window_extent(renderer)
            if rect.width <= ax.bbox.width or cols == 1:
                pad += 6 + rect.height / renderer.points_to_pixels(1)
                break
    if title:
        ax.set_title(title, pad=pad, fontsize=11, color="#162D45", weight="bold")


def warmup_note(rows, metric):
    """Le CSV contient les performances de chauffe, pas le nombre d'itérations."""
    counts = set()
    for row in rows:
        # bench() écrit un scalaire pour une seule itération, sinon une liste JSON.
        try:
            warm = json.loads(row.get("warmup", ""))
        except (ValueError, TypeError):
            return ""
        values = warm if isinstance(warm, list) else [warm]
        if not all(type(v) in (float, int) and v > 0 and math.isfinite(v) for v in values):
            return ""
        counts.add(len(values))
    if len(counts) > 1:
        return "Warm-up count varies by point"
    if not counts or counts == {0}:
        return ""
    count = counts.pop()
    unit = "iteration" if count == 1 else "iterations"
    suffix = " excluded" if metric in ("mean", "stdev") else ""
    return f"{count} warm-up {unit}{suffix}"


def plot_csv(args):
    if args.csv:
        if args.name:
            raise ValueError("Utiliser --csv ou --name, pas les deux ensemble.")
        path = args.csv.expanduser()
        folder = args.out.expanduser() if args.out else path.parent
    else:
        folder = (args.out or DEFAULT_OUT).expanduser() / (args.name or "")
        path = folder / CSV
    fields, rows = read_results(path, args.filters)
    if args.columns:
        print(f"{path}  ({len(rows)} lignes)")
        for col in fields:
            vals = list(dict.fromkeys(r[col] for r in rows))
            sample = ", ".join(v or "(vide)" for v in vals[:4])
            print(f"{col:18} {len(vals):4}  {sample[:80]}{' …' if len(vals)>4 or len(sample)>80 else ''}")
        return
    # Grille de réglage carrée : éviter une légende de 27 courbes.
    auto_grid = (
        not (args.x or args.group or args.facet)
        and set((*BLOCK_DIMS, "rank", "n")).issubset(fields)
        and all(r.get("version") == "myseq_blocked" and r["rank"]
                and r.get("M") == r.get("N") == r.get("K") == r["n"] for r in rows)
        and len({r["rank"] for r in rows}) > 1
        and len({(r.get("threads"), r.get("transA"), r.get("transB")) for r in rows}) == 1
    )
    if auto_grid:
        counts = {k: len({r[k] for r in rows}) for k in BLOCK_DIMS}
        if math.prod(counts.values()) == len({r["rank"] for r in rows}):
            axes = [k for k in BLOCK_DIMS if counts[k] > 1]
            args.x, args.group = axes[:1], axes[1:2]
            args.facet = axes[2:] + ["n"]
        else:
            # Blocs associés par position ou sélection partielle de la grille.
            # Une barre par triplet mesuré, sans cases vides pour les autres.
            args.x, args.group, args.facet = list(BLOCK_DIMS), [], ["n"]
    args.kind = args.kind or ("bar" if auto_grid else "line")
    x, args.group, facet = choose_axes(args, fields, rows)
    panels = make_panels(rows, x, args.group, facet, args)
    series = list(dict.fromkeys(s for p in panels.values() for s in p))
    # Les essais sont mélangés à l'exécution. Retrouver l'ordre numérique des blocs.
    if any(c in BLOCK_DIMS for c in facet + args.group):
        def dim_key(values):
            return tuple(map(int, values))
        if all(all(v.isdigit() for v in group) for group in series):
            series.sort(key=dim_key)
        if all(all(v.isdigit() for v in panel) for panel in panels):
            panels = dict(sorted(panels.items(), key=lambda p: dim_key(p[0])))
    if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", args.save_as):
        raise ValueError("--save-as attend un nom simple sans chemin.")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        raise ValueError("Installer Matplotlib sur la machine de tracé avec python3 -m pip install matplotlib.")

    cols = min(2, len(panels))
    height = math.ceil(len(panels)/cols)
    title = (args.title or "").strip()
    fig_height = 4.65 * height + (.55 if not title else 1.1)
    fig, axes = plt.subplots(height, cols, squeeze=False, sharey=True,
                             figsize=(9.4 if cols == 1 else 14.8, fig_height),
                             constrained_layout=True)
    try:
        if hasattr(fig, "get_layout_engine"):
            fig.get_layout_engine().set(w_pad=.20, h_pad=.15, wspace=.06, hspace=.085)
        if title:
            fig.suptitle(title, fontsize=16, fontweight="bold", color="#162D45")
        # Indiquer les paramètres fixes utiles pour relire la figure hors du script.
        notes = []
        fixed_fields = ["M", "N", "K", "threads", "ntasks"]
        if auto_grid:
            fixed_fields.extend(BLOCK_DIMS)
        for field in fixed_fields:
            if field in fields and field not in x + args.group + facet:
                vals = {r[field] for r in rows}
                if len(vals) == 1:
                    notes.append(f"{plot_label(field)} = {vals.pop()}")
        if "transA" in fields and "transB" in fields:
            cases = {r["transA"] + r["transB"] for r in rows}
            if len(cases) == 1:
                notes.append("Transpose case = " + cases.pop())
        if args.y in ("mean", "stdev"):
            count = sum(bool(re.fullmatch(r"run[0-9]+", f)) for f in fields)
            if count:
                unit = "measurement" if count == 1 else "measurements"
                notes.append(f"{count} {unit} per point")
        warmup = warmup_note(rows, args.y)
        if warmup:
            notes.append(warmup)
        if notes:
            sep = "    ·    "
            footer = fig.supxlabel(sep.join(notes), fontsize=9, color="#516479")
            # Ne pas élargir le PDF si de nombreux paramètres sont fixes.
            if len(notes) > 1 and footer.get_window_extent(fig.canvas.get_renderer()).width > .95 * fig.bbox.width:
                split = min(range(1, len(notes)),
                            key=lambda i: abs(len(sep.join(notes[:i])) - len(sep.join(notes[i:]))))
                footer.set_text(sep.join(notes[:split]) + "\n" + sep.join(notes[split:]))
        ylabel = plot_label(args.y)
        if args.error:
            ylabel += " ± " + ("standard deviation" if args.error == "stdev" else plot_label(args.error))
        if re.fullmatch(r"mean|stdev|run[0-9]+|warmup", args.y):
            ylabel += " (GFLOP/s)"
        annotations = {}
        for ax, (panel, data) in zip(axes.flat, panels.items()):
            annotations[ax] = draw_panel(ax, data, series, x, args)
            panel_header(ax, args.group, label_for(facet, panel))
            if ax.get_subplotspec().is_first_col():
                ax.set_ylabel(ylabel, labelpad=10)
        for ax in axes.flat[len(panels):]:
            ax.remove()
        if all(y-e >= 0 for data in panels.values() for pts in data.values() for y,e in pts.values()):
            top = axes[0, 0].get_ylim()[1]
            if args.values:
                peak = max(v + e for marks in annotations.values() for _, v, e, _ in marks)
                top = max(top, 1.15 * peak)
            axes[0, 0].set_ylim(0, top)
        # Fixer la géométrie des axes avant tout placement en coordonnées écran.
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        # Conserver les triplets horizontaux tant qu'ils tiennent côte à côte.
        rotated = False
        for ax in annotations:
            labels = ax.get_xticklabels()
            boxes = [lab.get_window_extent(renderer) for lab in labels]
            if any(a.x1 + renderer.points_to_pixels(5) > b.x0 for a, b in zip(boxes, boxes[1:])):
                plt.setp(labels, rotation=35, ha="right")
                rotated = True
        if rotated:
            fig.canvas.draw()
        if hasattr(fig, "set_layout_engine"):
            fig.set_layout_engine("none")
        else:
            fig.set_constrained_layout(False)
        if len(panels) > 1:
            separate_panels(fig, axes, renderer)
        for ax, marks in annotations.items():
            if marks:
                draw_values(ax, marks, renderer)
        folder.mkdir(parents=True, exist_ok=True)
        for ext in ("png", "pdf"):
            dest = folder / f"{args.save_as}.{ext}"
            fig.savefig(dest, dpi=180, bbox_inches="tight", pad_inches=.18)
            print(dest)
    finally:
        plt.close(fig)


def shape(value):
    if not re.fullmatch(r"[1-9]\d*x[1-9]\d*x[1-9]\d*",value):
        raise argparse.ArgumentTypeError("Forme attendue : 2x1x1")
    return tuple(map(int,value.split("x")))


def setup_completion(parser, run, draw):
    """La touche Tab ne doit déclencher ni benchmark, ni transfert, ni tracé."""
    if "_ARGCOMPLETE" not in os.environ:
        return
    try:
        import argcomplete
    except ImportError:
        # Si le shell a été configuré dans un autre environnement, s'arrêter
        # ici au lieu d'exécuter la commande en cours de saisie.
        sys.exit(1)

    def campaigns(parsed_args, **_):
        root = (parsed_args.out or DEFAULT_OUT).expanduser()
        try:
            return sorted(p.name for p in root.iterdir()
                          if (p / CSV).is_file() and re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", p.name))
        except OSError:
            return []

    def columns(parsed_args, action, prefix, **_):
        root = (parsed_args.out or DEFAULT_OUT).expanduser()
        path = (parsed_args.csv or root / (parsed_args.name or "") / CSV).expanduser()
        # Avant le choix d'une campagne, suggérer les colonnes classiques.
        names = "M N K n version mean stdev threads ntasks nodes transA transB MB KB NB rank score run1 run2 run3 run4".split()
        try:
            if path.is_file():
                with path.open(newline="", encoding="utf-8-sig") as f:
                    reader = csv.DictReader(f)
                    names = reader.fieldnames or []
                    if action.dest == "filters" and "=" in prefix:
                        key, tail = prefix.split("=", 1)
                        if key not in names:
                            return []
                        before, sep, _ = tail.rpartition(",")
                        # Limiter le temps de lecture sur les gros jeux de données.
                        from itertools import islice
                        values = {row.get(key) for row in islice(reader, 10000)}
                        return sorted(f"{key}={before}{sep}{v}" for v in values
                                      if v and re.fullmatch(r"[a-zA-Z0-9_.+-]+", v))
        except (OSError, UnicodeError, csv.Error):
            return []
        names = [c for c in names if re.fullmatch(r"[a-zA-Z0-9_.-]+", c)]
        if action.dest == "filters":
            return [c + "=" for c in names]
        if action.nargs == "+":
            already = getattr(parsed_args, action.dest, None) or []
            return [c for c in names if c not in already]
        return names

    def versions(parsed_args, **_):
        # Suggestions uniquement. Ne pas lancer perf_dgemm ou srun sur Tab.
        known = ("myseq_8x6", "myseq_12x4", "myseq_blocked", "myseq_avx",
                 "myseq_ijk", "myseq_jik", "myseq_kij", "myseq_jki", "myseq_adaptive",
                 "vendor", "seq", "omp", "omp_opt", "omp-t", "mpi", "starpu", "myseq_8x6_kblocked",
                 "myseq_8x6_mkblocked", "myseq_8x6_kmblocked", "myseq_Apacked")
        return [v for v in known if v not in (parsed_args.versions or [])]

    for option in draw._actions:
        if option.dest in ("x", "y", "group", "facet", "error", "filters"):
            option.completer = columns
        elif option.dest == "name":
            option.completer = campaigns
    for option in run._actions:
        if option.dest == "versions":
            option.completer = versions
        elif option.dest == "best_from":
            option.completer = lambda **_: sorted(p.parent.name for p in Path("campaigns").glob("*/dgemm.csv"))
    argcomplete.autocomplete(parser, always_complete_options=False)
    sys.exit(0)


def main():
    parser = argparse.ArgumentParser(description="Campagnes DGEMM sous Slurm. Détails : python3 scripts/dgemm.py run -h",allow_abbrev=False)
    sub = parser.add_subparsers(dest="action",required=True)
    run = sub.add_parser("run",help="Mesurer ou vérifier le lancement",allow_abbrev=False,
        description="Mesure : fournir --versions et choisir --sizes, --default-sizes ou les trois dimensions --M --N --K. Diagnostic seul : --check-env.",
        epilog="Exemple : python3 scripts/dgemm.py run --versions vendor --M 128 256 --N 512 --K 256 512 --cartesian --dry-run")
    run.add_argument("--versions",nargs="+",help="Noms passés à perf_dgemm -v")
    run.add_argument("--trans", nargs="+", type=str.upper, choices=TRANS,
                     help="Cas à mesurer dans l'ordre A, B. N = normal, T = transposé. Par défaut NN.")
    run.add_argument("--seq",help=argparse.SUPPRESS)
    run.add_argument("--vendor",help=argparse.SUPPRESS)
    run.add_argument("--sizes",type=int,nargs="+",help="Tailles de base n, inchangées avec --cartesian")
    run.add_argument("--cartesian", action="store_true",
                     help="Tester toutes les combinaisons dans M/N/K et dans MB/KB/NB. "
                          "Par défaut, association par position dans chaque groupe (listes de même longueur). "
                          "Chaque problème est testé avec chaque triplet de blocs pour myseq_blocked.")
    run.add_argument("--default-sizes",action="store_true",help=f"Tailles prédéfinies : {DEFAULT_SIZES}")
    group = run.add_mutually_exclusive_group()
    group.add_argument("--shapes",nargs="+",type=shape,metavar="MxNxK",help="Multiplicateurs, défaut 1x1x1")
    group.add_argument("--square",action="store_true",help="Matrices carrées (par défaut)")
    for key in MATRIX_DIMS:
        run.add_argument("--"+key, type=int, nargs="+",
                         help=f"Valeurs de {key}. Fournir M, N et K ensemble. Voir --cartesian.")
    run.add_argument("--tile", type=int, nargs="+", metavar="B",
                     help=f"Tailles de tuile (perf_dgemm -b) pour {', '.join(TILED)}. Défaut {DEFAULT_TILE}.")
    run.add_argument("--weak", action="store_true",
                     help="Scalabilité faible : --N donne le nombre de colonnes par thread. Avec --M --N --K.")
    run.add_argument("--iters",type=int,default=4,help="Mesures conservées (4)")
    run.add_argument("--warmup",type=int,default=1,help="Mesures initiales écartées (1)")
    run.add_argument("--wrapper",type=Path,help="Script Bash exécuté par srun avant le binaire, par exemple ./guix-seq.sh")
    target = run.add_mutually_exclusive_group()
    target.add_argument("--build", metavar="NOM_OU_CHEMIN",
                        help="Nom sous build/ (défaut : release-seq-openMP) ou chemin du répertoire de compilation, par exemple ./build/release-mpi")
    target.add_argument("--exe", type=Path, help="Chemin direct du binaire perf_dgemm")
    run.add_argument("--nodes",type=int,default=1)
    run.add_argument("--ntasks",type=int,default=1)
    run.add_argument("--cpus-per-task",type=int,help="Défaut : max(threads OpenMP, threads BLAS)")
    run.add_argument("--cpu-bind",default="cores")
    run.add_argument("--mpi",help="Plugin srun, voir srun --mpi=list")
    blocks = run.add_argument_group("Cache blocking de myseq_blocked")
    for dim in BLOCK_DIMS:
        blocks.add_argument("--"+dim, "--"+dim.lower(), dest=dim, type=int, nargs="+", metavar="N",
                            help=f"Valeurs de BLOCKSIZE_{dim}. Fournir MB, KB et NB ensemble. Voir --cartesian.")
    blocks.add_argument("--best-from", metavar="NOM", help="Réutiliser le triplet classé premier dans campaigns/NOM/dgemm.csv.")
    blocks.add_argument("--resume", action="store_true", help="Reprendre une grille interrompue avec les mêmes options et le même job.")
    run.add_argument("--threads",type=int,nargs="+",default=[1],help="Valeurs OMP_NUM_THREADS (1)")
    run.add_argument("--blas-threads",type=int,default=1,help="OpenBLAS, MKL et BLIS (1). 0 : suivre --threads")
    run.add_argument("--omp-places")
    run.add_argument("--omp-proc-bind")
    run.add_argument("--env",action="append",default=[],metavar="NOM=VALEUR",help="Surcharge répétable, par exemple OMPI_MCA_pml=ucx")
    run.add_argument("--unset",action="append",default=[],metavar="NOM",help="Retirer une variable héritée")
    mode = run.add_mutually_exclusive_group()
    mode.add_argument("--dry-run",action="store_true",help="Afficher les commandes sans les lancer")
    mode.add_argument("--check-env",action="store_true",help="Tester sur les nœuds sans mesurer")
    fetch = sub.add_parser("fetch", help="Copier uniquement le CSV avec scp", allow_abbrev=False)
    fetch.add_argument("--remote", default="plafrim:proj-HPC/equipe-3",
                       help="Racine distante du projet (défaut %(default)s)")
    fetch.add_argument("--out", type=Path, default=DEFAULT_OUT,
                       help="Racine locale des campagnes (défaut %(default)s)")
    draw = sub.add_parser("plot", help="Explorer le CSV local ou produire les figures PNG et PDF",
        allow_abbrev=False, formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Choisir les colonnes du CSV. Les noms sont sensibles à la casse (n et N).",
        epilog="""Exemples
  %(prog)s --name essai --columns
  %(prog)s --name essai --kind line --x M N K --y mean --group version --values
  %(prog)s --csv dgemm.csv --kind bar --x version --filter M=216 --save-as comparaison
  %(prog)s --csv dgemm.csv --x M --filter N=1024 --filter K=1024 --error stdev
  %(prog)s --name scaling --x threads --group version --facet M N K --xscale log2
  %(prog)s --name transpo --x n --group version --facet transA transB
  %(prog)s --name tune_nn --kind bar --x MB --group KB --facet NB n --error stdev
  %(prog)s --name tune_nn --filter rank=1,2,3 --x n --group version

Un triplet M N K constitue une catégorie dans l'ordre du CSV.
Une colonne X numérique est triée par valeur. Un filtre ne modifie jamais le CSV.
Les points ambigus exigent un filtre ou un regroupement supplémentaire.""")
    draw.add_argument("--csv", type=Path, help="Fichier local direct au lieu du CSV de campagne")
    draw.add_argument("--out", type=Path, help="Racine des campagnes (défaut ~/mini-chameleon/plots) ou dossier de sortie avec --csv")
    draw.add_argument("--columns", action="store_true", help="Lister les colonnes et des exemples de valeurs, sans tracé")
    draw.add_argument("--kind", "--type", choices=["line","bar","scatter"],
                      help="Courbes (défaut), barres groupées (grille de blocs) ou points")
    draw.add_argument("-x", "--x", nargs="+", metavar="COL", help="Une colonne ou plusieurs pour un axe combiné")
    draw.add_argument("-y", "--y", default="mean", metavar="COL", help="Colonne numérique (défaut mean)")
    draw.add_argument("--group", "--hue", nargs="+", metavar="COL", help="Une série par combinaison, par exemple version threads")
    draw.add_argument("--facet", nargs="+", metavar="COL", help="Un panneau par combinaison, par exemple transA transB")
    draw.add_argument("--filter", "--where", dest="filters", action="append", default=[], metavar="COL=V1,V2",
                      help="Valeurs alternatives séparées par une virgule. Les filtres répétés se cumulent.")
    draw.add_argument("--error", metavar="COL", help="Demi-longueur des barres d'erreur, par exemple stdev")
    draw.add_argument("--values", action="store_true", help="Afficher les valeurs proches côte à côte dans l’ordre de la légende (petites séries)")
    draw.add_argument("--xscale", choices=["linear","log2"], default="linear", help="Échelle pour un X numérique")
    draw.add_argument("--title", help="Titre général facultatif (aucun par défaut)")
    draw.add_argument("--save-as", default="dgemm", help="Nom sans extension pour les deux figures (défaut dgemm)")
    for p in (run,fetch,draw):
        p.add_argument("--name",help="Nom unique de campagne")
    setup_completion(parser, run, draw)
    if len(sys.argv)==1 or sys.argv[1:]==["run"]:
        if len(sys.argv)==2:
            print("Mesure : --versions V1 [V2 ...] et (--sizes N ... | --default-sizes | --M M --N N --K K)")
        (parser if len(sys.argv)==1 else run).print_help()
        return
    args = parser.parse_args()
    if args.name is not None and not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", args.name):
        parser.error("Nom invalide. Utiliser des lettres ASCII, chiffres, _, - ou .")
    args.campaign = Path("campaigns") / args.name if args.name else Path(".")
    if args.action == "run":
        a = args
        if a.seq or a.vendor:
            if a.versions:
                run.error("Choisir --versions seul.")
            a.versions = [a.seq or "seq",a.vendor or "vendor"]
        if not a.check_env and not a.versions:
            run.error("Préciser --versions seq vendor (ou une autre liste).")
        if any(getattr(a, name) is not None for name in MATRIX_DIMS):
            if a.sizes or a.default_sizes or a.shapes or a.square:
                run.error("Dimensions incompatibles avec les options de taille ou de forme.")
            try:
                validate_axes(a, MATRIX_DIMS)
            except ValueError as exc:
                run.error(str(exc))
        elif not a.check_env:
            if bool(a.sizes)==a.default_sizes:
                run.error("Choisir --sizes 128 256, --default-sizes ou --M ... --N ... --K ...")
            a.sizes = a.sizes or DEFAULT_SIZES
        a.shapes = a.shapes or [(1,1,1)]
        for items in (a.threads,a.versions or [],a.sizes or [],a.shapes,a.trans or [],a.tile or []):
            if len(items)!=len(set(items)):
                run.error("Valeurs dupliquées dans une liste.")
        if min([a.nodes,a.ntasks,*a.threads,*(a.sizes or []),*(a.tile or [])])<1 or a.blas_threads<0 or a.iters<2 or a.warmup<0:
            run.error("Paramètres positifs, --iters >= 2 et --warmup >= 0.")
        if a.weak and a.M is None:
            run.error("--weak demande --M, --N et --K.")
        if a.tile and not a.check_env and not set(TILED).intersection(a.versions):
            run.error(f"--tile concerne seulement {', '.join(TILED)}.")
        if a.ntasks<a.nodes or (a.ntasks>1 and (not a.mpi or a.mpi=="none" or not (a.exe or a.build))):
            run.error("Il faut ntasks >= nodes. En multitâche, fournir --mpi et choisir un binaire MPI avec --build ou --exe.")
        if a.cpus_per_task is not None and a.cpus_per_task<max(*a.threads,a.blas_threads):
            run.error("Nombre de CPU par tâche insuffisant pour les threads demandés.")
        if max(a.threads)>1 and a.blas_threads>1:
            print("Attention au parallélisme imbriqué OpenMP et BLAS.",file=sys.stderr)
        if not a.exe:
            build = a.build or "release-seq-openMP"
            if "/" in build or build in (".", "..", "~"):
                base = Path(build).expanduser()
            else:
                base = Path("build") / build
            a.exe = base / "testings/perf_dgemm"
            if not a.exe.exists() and (base/"testing/perf_dgemm").exists():
                a.exe = base/"testing/perf_dgemm"
        a.exe = a.exe.expanduser().absolute()
        if a.wrapper:
            a.wrapper = a.wrapper.expanduser().absolute()
            if not a.dry_run and not a.wrapper.is_file():
                run.error(f"Wrapper introuvable : {a.wrapper}")
            if a.wrapper.name == "guix-seq.sh" and a.ntasks > 1:
                run.error("guix-seq.sh est prévu pour une seule tâche.")
        a.overrides = {}
        for item in a.env:
            key,sep,val = item.partition("=")
            if not sep or key in a.unset or key in a.overrides:
                run.error("Chaque --env NOM=VALEUR doit être unique et compatible avec --unset.")
            a.overrides[key] = val
        for key in [*a.unset,*a.overrides]:
            if (not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*",key) or
                key.startswith(("SLURM_","PMIX_","PMI_","SRUN_")) or
                key in (*BLAS,"OMP_NUM_THREADS","LC_ALL") or
                (key=="OMP_DYNAMIC" and key in a.unset) or
                (key=="OMP_PLACES" and a.omp_places) or (key=="OMP_PROC_BIND" and a.omp_proc_bind)):
                run.error(f"Variable réservée ou conflictuelle : {key}. Utiliser les options dédiées.")
        if a.name and not (a.check_env or a.dry_run) and (a.campaign/CSV).exists():
            run.error("Campagne déjà enregistrée. Choisir un autre --name.")
        try:
            a.blocks = block_grid(a)
            if a.resume and (a.dry_run or a.check_env or len(a.blocks) < 2):
                run.error("--resume concerne une grille de plusieurs triplets, hors diagnostic et simulation.")
            bench(a)
        except (OSError, ValueError, csv.Error, subprocess.CalledProcessError) as exc:
            run.error(str(exc))
    else:
        try:
            if args.action == "fetch":
                fetch_csv(args)
            else:
                plot_csv(args)
        except (OSError, ValueError, csv.Error, subprocess.CalledProcessError) as exc:
            parser.error(str(exc))


if __name__ == "__main__":
    main()
