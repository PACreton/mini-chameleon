#!/usr/bin/env python3
"""PlaFRIM (racine du projet) : python3 dgemm.py run --versions seq vendor --wrapper ./guix-seq.sh --default-sizes --name avx
Mac : python3 dgemm.py fetch --name avx
Recréer les figures localement : python3 dgemm.py plot --name avx
"""
import argparse
import csv
import os
from pathlib import Path
import re
import shlex
import json
import statistics
import subprocess
import sys

DEFAULT_SIZES = [24, 32, 40, 48, 64, 80, 96, 112, 128, 160, 192, 224, 256,
         320, 384, 448, 512, 640, 768, 832, 896, 960, 1024, 1056, 1152,
         1280, 1536, 1792, 2048]
RATE = re.compile(r'([+-]?(?:\d+(?:[.,]\d*)?|[.,]\d+)(?:[eE][+-]?\d+)?)\s*GFlops?(?:/s)?\b', re.I)
CSV = "dgemm.csv"


BLAS = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")
TRACK = ("OMP_NUM_THREADS", "OMP_PROC_BIND", "OMP_PLACES", "OMP_DYNAMIC",
         *BLAS, "OMPI_MCA_pml", "OMPI_MCA_btl", "OMPI_MCA_mtl", "UCX_TLS", "FI_PROVIDER")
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
    for key in BLAS:
        env[key] = str(a.blas_threads)
    cpus = a.cpus_per_task or max(threads, a.blas_threads)
    cmd = ["srun", f"--nodes={a.nodes}", f"--ntasks={a.ntasks}",
           f"--cpus-per-task={cpus}", f"--cpu-bind={a.cpu_bind}", "--export=ALL"]
    if a.mpi:
        cmd.append("--mpi=" + a.mpi)
    if a.wrapper:
        cmd.extend(["bash", str(a.wrapper)])
    return cmd, env, cpus


def cases(a):
    if a.M:
        yield 1, (a.M, a.N, a.K)
    else:
        for size in a.sizes:
            for shape in a.shapes:
                yield size, tuple(size * x for x in shape)


def bench(a):
    dest = a.campaign / CSV
    if not a.dry_run and not os.getenv("SLURM_JOB_ID"):
        sys.exit("Allocation absente. Vérifier SLURM_JOB_ID dans le shell de lancement.")
    if not a.dry_run and not os.access(a.exe, os.X_OK):
        sys.exit(f"Exécutable absent ou non exécutable : {a.exe}. Vérifier --build ou --exe.")
    configs = []
    for t in a.threads:
        cmd, env, cpus = launch(a, t)
        keys = TRACK if not a.wrapper else tuple(dict.fromkeys((*TRACK[:7], *a.overrides)))
        settings = {k:env[k] for k in keys if k in env and k in TRACK}
        if a.wrapper:
            for k in a.overrides.keys() - set(TRACK):
                print(f"{k} est transmis au wrapper, sans contrôle de sa valeur dans le conteneur.")
        print(shlex.join(cmd), settings, flush=True)
        hosts = "simulation"
        if a.wrapper and not a.dry_run:
            hosts = check_wrapped(a, cmd, env, settings)
        elif not a.dry_run:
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
        configs.append((t, cmd, env, cpus, hosts, settings))
    if a.check_env:
        return
    if not a.dry_run:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix("." + os.environ["SLURM_JOB_ID"] + ".part")
    with (open(os.devnull,"w") if a.dry_run else tmp.open("w", newline="")) as f:
        writer = csv.writer(f)
        writer.writerow(["host","n","M","N","K","version","mean","stdev","warmup",
                         "threads","cpus_per_task","nodes","ntasks","cpu_bind","mpi",
                         "job","exe","wrapper","environment","explicit"] +
                        [f"run{i+1}" for i in range(a.iters)])
        for size, (m,n,k) in cases(a):
            for t, cmd, env, cpus, hosts, settings in configs:
                for v in a.versions:
                    count = a.iters + a.warmup
                    call = cmd + [str(a.exe), "-v", v, "-i", str(count),
                                  "-M", str(m), "-N", str(n), "-K", str(k)]
                    if a.dry_run:
                        print(shlex.join(call))
                        continue
                    out = subprocess.check_output(call, text=True, env=env)
                    rates = [float(x.replace(",", ".")) for x in RATE.findall(out)]
                    if len(rates) != count or any(x <= 0 for x in rates) or "FAIL" in out:
                        sys.exit(f"{shlex.join(call)}\nAttendu : {count} mesures au total "
                                 "(un seul rang doit afficher les performances).\n" + out)
                    warm, values = rates[:a.warmup], rates[a.warmup:]
                    avg = statistics.mean(values)
                    writer.writerow([hosts,size,m,n,k,v,avg,statistics.stdev(values),
                                     warm[0] if len(warm)==1 else json.dumps(warm),
                                     t,cpus,a.nodes,a.ntasks,a.cpu_bind,a.mpi,
                                     env["SLURM_JOB_ID"],a.exe,a.wrapper or "",json.dumps(settings),int(bool(a.M)),*values])
                    f.flush()
                    print(f"{v} {m}×{n}×{k} OMP={t} : {avg:.3f} GFLOP/s", flush=True)
    if a.dry_run:
        return
    if a.name:
        os.link(tmp, dest)
        tmp.unlink()
    else:
        tmp.replace(dest)
    print(dest)


def plot(folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with (folder / CSV).open() as f:
        rows = list(csv.DictReader(f))
    panels = {}
    first = rows[0]
    explicit = first.get("explicit") == "1"
    multi = len({r.get("threads","1") for r in rows}) > 1
    for r in rows:
        size = int(r["n"])
        shape = tuple(int(r[key]) // size for key in "MNK")
        t = r.get("threads","1")
        key = (r["version"], t if multi and not explicit else "")
        x = int(t) if explicit else size
        panels.setdefault(shape,{}).setdefault(key,[]).append((x,float(r["mean"])))
    cols = min(2,len(panels))
    height = (len(panels)+cols-1)//cols
    fig, axes = plt.subplots(height,cols,squeeze=False,figsize=(8 if cols==1 else 12,4*height+1),
                             constrained_layout=True,sharey=True)
    count = sum(k.startswith("run") for k in first)
    omp = "variable" if multi else first.get("threads","1")
    fig.suptitle(f"DGEMM · {first.get('ntasks',1)} tâche(s) · OMP={omp} · {count} mesures")
    for ax,(shape,series) in zip(axes.flat,panels.items()):
        title = " × ".join(str(x) if explicit else ("n" if x==1 else f"{x}n") for x in shape)
        ax.set_title(title)
        ticks = sorted({x for points in series.values() for x,_ in points})
        for i,((v,t),points) in enumerate(series.items()):
            x,y = zip(*sorted(points))
            label = f"{v} · OMP={t}" if t else v
            if len(ticks)==1:
                ax.bar(i,y[0],label=label,hatch="//" if v=="vendor" else None)
            else:
                ax.plot(x,y,ls="--" if v=="vendor" else "-",marker="os^DvP"[i%6],
                        ms=4,label=label)
        if len(ticks)==1:
            ax.set_xticks([])
            if not explicit:
                ax.set_xlabel(f"n = {ticks[0]}")
        else:
            ax.set_xscale("log",base=2)
            step = max(1,(len(ticks)+6)//7)
            shown = sorted(set(ticks[::step]+[ticks[-1]]))
            ax.set_xticks(shown)
            ax.set_xticklabels(shown,rotation=25)
            ax.minorticks_off()
            ax.set_xlabel("Threads OpenMP demandés" if explicit else "Taille de base n")
        ax.grid(axis="y",alpha=.22)
        ax.legend(frameon=False)
    for ax in axes.flat[len(panels):]:
        ax.remove()
    axes[0,0].set_ylim(bottom=0)
    fig.supylabel("Performance (GFLOP/s)")
    for ext in ("png","pdf"):
        fig.savefig(folder / ("dgemm." + ext),dpi=200)
    print(folder)


def shape(value):
    if not re.fullmatch(r"[1-9]\d*x[1-9]\d*x[1-9]\d*",value):
        raise argparse.ArgumentTypeError("Forme attendue : 2x1x1")
    return tuple(map(int,value.split("x")))


def main():
    parser = argparse.ArgumentParser(description="Campagnes DGEMM sous Slurm. Détails : python3 dgemm.py run -h",allow_abbrev=False)
    sub = parser.add_subparsers(dest="action",required=True)
    run = sub.add_parser("run",help="Mesurer ou vérifier le lancement",allow_abbrev=False,
        description="Mesure : fournir --versions et choisir --sizes, --default-sizes ou les trois dimensions --M --N --K. Diagnostic seul : --check-env.",
        epilog="Exemple : python3 dgemm.py run --versions seq vendor --sizes 128 512 --name naive")
    run.add_argument("--versions",nargs="+",help="Noms passés à perf_dgemm -v")
    run.add_argument("--seq",help=argparse.SUPPRESS)
    run.add_argument("--vendor",help=argparse.SUPPRESS)
    run.add_argument("--sizes",type=int,nargs="+",help="Tailles de base n")
    run.add_argument("--default-sizes",action="store_true",help="Balayage prédéfini de 24 à 2048")
    group = run.add_mutually_exclusive_group()
    group.add_argument("--shapes",nargs="+",type=shape,metavar="MxNxK",help="Multiplicateurs, défaut 1x1x1")
    group.add_argument("--square",action="store_true",help="Matrices carrées (par défaut)")
    for key in "MNK":
        run.add_argument("--"+key,type=int,help="Dimension fixe, fournir les trois")
    run.add_argument("--iters",type=int,default=4,help="Mesures conservées (4)")
    run.add_argument("--warmup",type=int,default=1,help="Mesures initiales écartées (1)")
    run.add_argument("--wrapper",type=Path,help="Script Bash exécuté par srun avant le binaire, par exemple ./guix-seq.sh")
    target = run.add_mutually_exclusive_group()
    target.add_argument("--build", metavar="NOM_OU_CHEMIN",
                        help="Nom sous build/ (défaut : release-seq) ou chemin du répertoire de compilation, par exemple ./build/release-mpi")
    target.add_argument("--exe", type=Path, help="Chemin direct du binaire perf_dgemm")
    run.add_argument("--nodes",type=int,default=1)
    run.add_argument("--ntasks",type=int,default=1)
    run.add_argument("--cpus-per-task",type=int,help="Défaut : max(threads OpenMP, threads BLAS)")
    run.add_argument("--cpu-bind",default="cores")
    run.add_argument("--mpi",help="Plugin srun, voir srun --mpi=list")
    run.add_argument("--threads",type=int,nargs="+",default=[1],help="Valeurs OMP_NUM_THREADS (1)")
    run.add_argument("--blas-threads",type=int,default=1,help="OpenBLAS, MKL et BLIS (1)")
    run.add_argument("--omp-places")
    run.add_argument("--omp-proc-bind")
    run.add_argument("--env",action="append",default=[],metavar="NOM=VALEUR",help="Surcharge répétable, par exemple OMPI_MCA_pml=ucx")
    run.add_argument("--unset",action="append",default=[],metavar="NOM",help="Retirer une variable héritée")
    mode = run.add_mutually_exclusive_group()
    mode.add_argument("--dry-run",action="store_true",help="Afficher les commandes sans les lancer")
    mode.add_argument("--check-env",action="store_true",help="Tester sur les nœuds sans mesurer")
    fetch = sub.add_parser("fetch",help="Rapatrier le CSV et tracer")
    fetch.add_argument("--remote",default="plafrim:proj-HPC/equipe-3")
    draw = sub.add_parser("plot",help="Tracer le CSV local")
    for p in (fetch,draw):
        p.add_argument("--out",type=Path,default=Path.home()/"mini-chameleon/plots")
    for p in (run,fetch,draw):
        p.add_argument("--name",help="Nom unique de campagne")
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
        dims = [a.M,a.N,a.K]
        if any(x is not None for x in dims):
            if not all(x and x>0 for x in dims) or a.sizes or a.default_sizes or a.shapes or a.square:
                run.error("Utiliser --M --N --K ensemble, sans --sizes, --default-sizes ni --shapes.")
        elif not a.check_env:
            if bool(a.sizes)==a.default_sizes:
                run.error("Choisir --sizes 128 256, --default-sizes ou --M ... --N ... --K ...")
            a.sizes = a.sizes or DEFAULT_SIZES
        a.shapes = a.shapes or [(1,1,1)]
        for items in (a.threads,a.versions or [],a.sizes or [],a.shapes):
            if len(items)!=len(set(items)):
                run.error("Valeurs dupliquées dans une liste.")
        if min([a.nodes,a.ntasks,a.blas_threads,*a.threads,*(a.sizes or [])])<1 or a.iters<2 or a.warmup<0:
            run.error("Paramètres positifs, --iters >= 2 et --warmup >= 0.")
        if a.ntasks<a.nodes or (a.ntasks>1 and (not a.mpi or a.mpi=="none" or not (a.exe or a.build))):
            run.error("Il faut ntasks >= nodes. En multitâche, fournir --mpi et choisir un binaire MPI avec --build ou --exe.")
        if a.cpus_per_task is not None and a.cpus_per_task<max(*a.threads,a.blas_threads):
            run.error("Nombre de CPU par tâche insuffisant pour les threads demandés.")
        if max(a.threads)>1 and a.blas_threads>1:
            print("Attention au parallélisme imbriqué OpenMP et BLAS.",file=sys.stderr)
        if not a.exe:
            build = a.build or "release-seq"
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
        bench(a)
    else:
        folder = args.out.expanduser() / (args.name or "")
        folder.mkdir(parents=True,exist_ok=True)
        if args.action == "fetch":
            tmp = folder / (CSV + ".part")
            subprocess.run(["scp",args.remote.rstrip("/") + "/" + str(args.campaign / CSV),str(tmp)],check=True)
            tmp.replace(folder / CSV)
        plot(folder)


if __name__ == "__main__":
    main()
