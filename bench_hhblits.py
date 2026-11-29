import argparse
import os
import subprocess
import time
from pathlib import Path

from common import append_row, read_fasta

parser = argparse.ArgumentParser()
parser.add_argument("--length", type=int, required=True)
parser.add_argument("--n", type=int, default=20)
parser.add_argument("--db", required=True)
parser.add_argument("--cpu", type=int, default=4)
parser.add_argument("--iterations", type=int, default=3)
parser.add_argument("--queries", default="queries")
parser.add_argument("--a3m-dir", default="results/a3m")
parser.add_argument("--out", default="results/hhblits.csv")
args = parser.parse_args()

out_dir = Path(args.a3m_dir) / f"L{args.length}"
out_dir.mkdir(parents=True, exist_ok=True)

for name, seq in read_fasta(f"{args.queries}/L{args.length}.fasta")[: args.n]:
    fasta = out_dir / f"{name}.fasta"
    a3m = out_dir / f"{name}.a3m"
    fasta.write_text(f">{name}\n{seq}\n")
    cmd = ["hhblits", "-i", fasta, "-oa3m", a3m, "-o", "/dev/null", "-d", args.db,
           "-n", str(args.iterations), "-cpu", str(args.cpu), "-v", "0"]

    start = time.perf_counter()
    proc = subprocess.Popen(cmd)
    _, status, usage = os.wait4(proc.pid, 0)
    proc.returncode = os.waitstatus_to_exitcode(status)
    wall_s = time.perf_counter() - start

    row = {
        "name": name,
        "length": args.length,
        "cpu": args.cpu,
        "iterations": args.iterations,
        "wall_s": round(wall_s, 2),
        "peak_ram_gb": round(usage.ru_maxrss / 1e6, 2),
        "msa_depth": sum(line.startswith(">") for line in open(a3m)) if a3m.exists() else 0,
        "exit_code": proc.returncode,
    }
    append_row(args.out, row)
    print(row)
