import subprocess
import math
import pandas as pd
import matplotlib.pyplot as plt

START_SIZE=50
MAX_SIZE=1000000
N=START_SIZE
FILENAME = "ddotseq_benchmark.csv"

with open(FILENAME, mode='w') as csv:
    csv.write("size,nb_of_operations\n")
    while (N <= MAX_SIZE):
        result = subprocess.run(["./../build/debug/testings/perf_ddot", "-v", "seq", "-N", str(N)], capture_output=True, text=True, check=True)
        output = result.stdout.strip().split('\n')[1].split(':')
        gflops = float(output[1].strip().split(' ')[0])
        size = int(output[0].strip().split('=')[1])
        csv.write(f"{size}, {gflops}\n")
        N = math.floor(N*1.25)

data = pd.read_csv("ddotseq_benchmark.csv")
plt.ylabel("Nombre d'opérations (GFlop/s)")
plt.yscale("log", base=10)
plt.xlabel("Taille du problème (N)")
plt.xscale("log")
plt.title("Benchmark ddot_seq")
plt.plot(data["size"], data["nb_of_operations"], marker="o")
plt.grid(visible=True, which='both')
plt.savefig("benchmark.png")
