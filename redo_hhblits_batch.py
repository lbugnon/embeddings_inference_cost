"""Re-measure one HHblits batch of a finished run and replace its row in costs.csv.

Used when a batch's wall time is invalid (e.g. the process was paused). Same queries, database
and options as run.py (hhblits_omp, -n <iterations>, -cpu <hhblits_cpu>). The replacement is
recorded in config.json under "remeasured".

  python redo_hhblits_batch.py results/<run> --length 100 --batch 0 --reason "paused 15 min"
"""
import argparse
import json
import os
import shutil
import statistics
import subprocess
import time
from datetime import datetime
from pathlib import Path

from common import FIELDS, read_fasta, read_rows, sig, write_rows

parser = argparse.ArgumentParser()
parser.add_argument("run_dir", type=Path)
parser.add_argument("--length", type=int, required=True)
parser.add_argument("--batch", type=int, required=True)
parser.add_argument("--reason", default="")
cli = parser.parse_args()

config = json.loads((cli.run_dir / "config.json").read_text())
args = argparse.Namespace(**config["args"])
queries = read_fasta(cli.run_dir / "queries" / f"L{cli.length}.fasta")
batch = queries[cli.batch * args.batch_size: (cli.batch + 1) * args.batch_size]
out_dir = cli.run_dir / "a3m" / f"L{cli.length}"
work = out_dir / "omp"
work.mkdir(parents=True, exist_ok=True)

(work / "q.fasta").write_text("".join(f">{name}\n{seq}\n" for name, seq in batch))
subprocess.run(["ffindex_from_fasta", "-s", work / "q.ffdata", work / "q.ffindex", work / "q.fasta"],
               check=True, capture_output=True)
start = time.perf_counter()
proc = subprocess.Popen(["hhblits_omp", "-i", work / "q", "-d", args.db, "-oa3m", work / "a3m",
                         "-n", str(args.hhblits_iterations), "-cpu", str(args.hhblits_cpu), "-v", "0"],
                        stdout=subprocess.DEVNULL)
_, status, usage = os.wait4(proc.pid, 0)
wall = time.perf_counter() - start
code = os.waitstatus_to_exitcode(status)
if code == 0:
    data = (work / "a3m.ffdata").read_bytes()
    for line in open(work / "a3m.ffindex"):
        name, offset, size = line.split("\t")
        (out_dir / f"{name}.a3m").write_bytes(data[int(offset): int(offset) + int(size)].rstrip(b"\0"))
shutil.rmtree(work)
depths = [sum(l.startswith(">") for l in open(out_dir / f"{n}.a3m")) for n, _ in batch
          if (out_dir / f"{n}.a3m").exists()]

costs = cli.run_dir / "costs.csv"
rows = read_rows(costs)
target = [i for i, r in enumerate(rows) if r["method"] == "hhblits" and int(r["length"]) == cli.length
          and int(r["batch"]) == cli.batch]
assert len(target) == 1, f"expected one hhblits row for L={cli.length} batch {cli.batch}, found {len(target)}"
old = dict(rows[target[0]])
rows[target[0]].update({"time_s": sig(wall), "cpu_s": sig(usage.ru_utime + usage.ru_stime),
                        "peak_ram_gb": round(usage.ru_maxrss / 1e6, 3),
                        "msa_depth": statistics.median(depths) if depths else 0, "exit_code": code})
write_rows(costs, [{k: r.get(k, "") for k in FIELDS} for r in rows], append=False)

config.setdefault("remeasured", []).append({"when": datetime.now().isoformat(), "reason": cli.reason,
                                            "old": old, "new": rows[target[0]]})
(cli.run_dir / "config.json").write_text(json.dumps(config, indent=2))
print(f"L={cli.length} batch {cli.batch}: {old['time_s']} s -> {rows[target[0]]['time_s']} s, exit {code}")
