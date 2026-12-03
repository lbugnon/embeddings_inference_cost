"""Run the whole benchmark, step by step, into one new folder results/<run>/.

  queries/        sampled sequences, cut to each length (batch size x batches per length)
  a3m/            HHblits MSAs (read by msat)
  logs/           output of every step
  config.json     settings, hardware and software versions
  costs.csv       every measurement of this run, one row per batch (the only output)

Steps: sample queries, then rounds: round k runs batch k at every length (shortest first):
HHblits, then every (embedding, device) in its own process (bench_embed.py). So after round 1
there is one point per length, and each round adds one more. Every method gets the same
sequences. Nothing runs in parallel with anything else. Each batch is added to costs.csv as soon
as it finishes; if something crashes, --resume <run folder> runs the missing batches.
"""
import argparse
import json
import os
import platform
import random
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

from common import physical_cores, read_fasta, read_rows, sig, write_rows

parser = argparse.ArgumentParser()
parser.add_argument("--fasta", default="data/uniprot_sprot.fasta.gz", help="pool to sample queries from")
parser.add_argument("--db", default="data/uniref30/UniRef30_2023_02", help="HHblits database")
parser.add_argument("--lengths", type=int, nargs="+", default=[100, 250, 500, 750, 1000])
parser.add_argument("--batch-size", type=int, default=128, help="halved for a step that runs out of memory")
parser.add_argument("--batches", type=int, default=5, help="batches per length")
parser.add_argument("--methods", nargs="+", default=["onehot", "esm2", "prott5", "msat"])
parser.add_argument("--devices", nargs="+", default=["cuda", "cpu"])
parser.add_argument("--hhblits-cpu", type=int, default=physical_cores())
parser.add_argument("--hhblits-iterations", type=int, default=3)
parser.add_argument("--synthetic-msa", action="store_true", help="skip HHblits, random MSAs for msat")
parser.add_argument("--length-slack", type=float, default=1.1,
                    help="queries for length L are proteins of L to slack*L residues, trimmed to L")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--name", default="", help="added to the run folder name")
parser.add_argument("--resume", help="finish this run folder, with its stored settings")
args = parser.parse_args()

resuming = bool(args.resume)
if resuming:
    run_dir = Path(args.resume)
    config = json.loads((run_dir / "config.json").read_text())
    args = argparse.Namespace(**{**vars(parser.parse_args([])), **config["args"]})
else:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = Path("results") / (stamp + (f"_{args.name}" if args.name else ""))
    run_dir.mkdir(parents=True)
costs = run_dir / "costs.csv"
(run_dir / "logs").mkdir(exist_ok=True)
log_file = open(run_dir / "run.log", "a")
started = time.time()


def log(message):
    line = f"[{datetime.now():%H:%M:%S} +{(time.time() - started) / 60:.0f}m] {message}"
    print(line, flush=True)
    log_file.write(line + "\n")
    log_file.flush()


def command_output(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def environment():
    def pkg(name):
        try:
            return version(name)
        except Exception:
            return None
    cpu = next((l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "")
    mem_kb = next(int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemTotal"))
    return {
        "host": platform.node(),
        "cpu": cpu,
        "physical_cores": physical_cores(),
        "ram_gb": round(mem_kb / 1e6, 1),
        "gpu": command_output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]),
        "python": platform.python_version(),
        "packages": {p: pkg(p) for p in ["torch", "fair-esm", "transformers", "numpy", "scipy"]},
        "hhblits": (command_output(["hhblits", "-h"]).splitlines() or [None])[0],
        "git_commit": command_output(["git", "rev-parse", "HEAD"]),
        "git_dirty": bool(command_output(["git", "status", "--porcelain", "--untracked-files=no"])),
    }


if resuming:
    config.setdefault("resumed", []).append(datetime.now().isoformat())
else:
    config = {"args": vars(args), "environment": environment(), "started": datetime.now().isoformat()}
(run_dir / "config.json").write_text(json.dumps(config, indent=2))
log(f"run folder {run_dir}" + (" (resumed)" if resuming else ""))

previous = read_rows(costs) if costs.exists() else []
done = {(r["method"], r["device"], int(r["length"]), int(r["batch"])) for r in previous}
# batch size that fitted in memory so far, per (method, device, length); later batches start there
fits = {}
for r in previous:
    key = (r["method"], r["device"], int(r["length"]))
    fits[key] = min(fits.get(key, args.batch_size), int(r["batch_size"]))
failures = []

# ---- 1. queries: batch_size x batches per length, the same for every method ---------------
query_dir = run_dir / "queries"
n_queries = args.batch_size * args.batches
if not query_dir.exists():
    query_dir.mkdir()
    records = [(name.split("|")[1] if "|" in name else name, seq) for name, seq in read_fasta(args.fasta)]
    random.seed(args.seed)
    for length in args.lengths:
        # whole proteins of about this length (L to 1.1 L, trimmed to L), not fragments of longer ones
        pool = [(name, seq) for name, seq in records if length <= len(seq) <= args.length_slack * length]
        with open(query_dir / f"L{length}.fasta", "w") as f:
            for name, seq in random.sample(pool, n_queries):
                seq = "".join(c if c in "ACDEFGHIKLMNPQRSTVWY" else "X" for c in seq[:length])
                f.write(f">{name}\n{seq}\n")
        log(f"L={length}: {n_queries} queries sampled from {len(pool)} sequences of {args.fasta}")

# ---- 2. HHblits: defaults except -n 3 (as the MSA Transformer authors) --------------------
# A batch is one hhblits_omp call over all its queries (one thread per query, --hhblits-cpu
# queries at a time). If hhblits_omp fails, the rest runs one query at a time with hhblits.
a3m_root = run_dir / "a3m"
hhblits_mode = "omp"


def wait(cmd):
    """Run cmd; returns (wall s, CPU s, peak RSS GB, exit code)."""
    start = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL)
    _, status, usage = os.wait4(proc.pid, 0)
    return (time.perf_counter() - start, usage.ru_utime + usage.ru_stime, usage.ru_maxrss / 1e6,
            os.waitstatus_to_exitcode(status))


def hhblits_omp(batch, work):
    shutil.rmtree(work, ignore_errors=True)  # leftovers of an interrupted batch
    work.mkdir(parents=True)
    (work / "q.fasta").write_text("".join(f">{name}\n{seq}\n" for name, seq in batch))
    subprocess.run(["ffindex_from_fasta", "-s", work / "q.ffdata", work / "q.ffindex", work / "q.fasta"],
                   check=True, capture_output=True)
    wall, cpu, ram, code = wait(["hhblits_omp", "-i", work / "q", "-d", args.db, "-oa3m", work / "a3m",
                                 "-n", str(args.hhblits_iterations), "-cpu", str(args.hhblits_cpu), "-v", "0"])
    if code == 0:  # unpack the a3m ffindex into one file per query
        data = (work / "a3m.ffdata").read_bytes()
        for line in open(work / "a3m.ffindex"):
            name, offset, size = line.split("\t")
            (work.parent / f"{name}.a3m").write_bytes(data[int(offset): int(offset) + int(size)].rstrip(b"\0"))
    shutil.rmtree(work)
    return wall, cpu, ram, code


def hhblits_one_by_one(batch, out_dir):
    wall = cpu = ram = 0
    code = 0
    for name, seq in batch:
        (out_dir / f"{name}.fasta").write_text(f">{name}\n{seq}\n")
        w, c, r, e = wait(["hhblits", "-i", out_dir / f"{name}.fasta", "-oa3m", out_dir / f"{name}.a3m",
                           "-o", "/dev/null", "-d", args.db, "-n", str(args.hhblits_iterations),
                           "-cpu", str(args.hhblits_cpu), "-v", "0"])
        wall, cpu, ram, code = wall + w, cpu + c, max(ram, r), code or e
    return wall, cpu, ram, code


def run_hhblits(length, index):
    global hhblits_mode
    out_dir = a3m_root / f"L{length}"
    out_dir.mkdir(parents=True, exist_ok=True)
    batch = read_fasta(query_dir / f"L{length}.fasta")[index * args.batch_size: (index + 1) * args.batch_size]
    if hhblits_mode == "omp":
        wall, cpu, ram, code = hhblits_omp(batch, out_dir / "omp")
        if code != 0:
            log(f"  hhblits_omp failed (exit {code}), running one query at a time from now on")
            hhblits_mode = "sequential"
    if hhblits_mode == "sequential":
        wall, cpu, ram, code = hhblits_one_by_one(batch, out_dir)
    depths = [sum(l.startswith(">") for l in open(out_dir / f"{n}.a3m"))
              for n, _ in batch if (out_dir / f"{n}.a3m").exists()]
    row = {"method": "hhblits", "device": "cpu", "mode": hhblits_mode, "threads": args.hhblits_cpu,
           "length": length, "batch_size": len(batch), "batch": index,
           "time_s": sig(wall), "cpu_s": sig(cpu), "peak_ram_gb": round(ram, 3),
           "msa_depth": statistics.median(depths) if depths else 0, "exit_code": code}
    write_rows(costs, [row])
    if code != 0:
        failures.append(f"hhblits L={length} batch {index}: exit {code}")
    log(f"HHblits L={length} batch {index}: {wall / len(batch):.3g} s/seq, peak RAM {ram:.3g} GB, "
        f"median depth {row['msa_depth']}, {len(depths)}/{len(batch)} MSAs, exit {code} ({hhblits_mode})")


# ---- 3. embeddings, one process per (method, device, length, batch) ----------------------
def run_embedding(method, device, length, index):
    key = (method, device, length)
    name = f"{method}_{device}_L{length}_b{index}"
    part, log_path = run_dir / "logs" / f"{name}.csv", run_dir / "logs" / f"{name}.log"
    cmd = [sys.executable, "bench_embed.py", method, "--length", str(length), "--device", device,
           "--batch", str(index), "--batch-size", str(fits.get(key, args.batch_size)),
           "--stride", str(args.batch_size),
           "--queries", str(query_dir), "--a3m-dir", str(a3m_root), "--out", str(part)]
    if args.synthetic_msa:
        cmd += ["--synthetic-msa"]
    with open(log_path, "w") as out:
        result = subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT)
    if result.returncode != 0 or not part.exists():
        failures.append(f"{method} {device} L={length} batch {index}: exit {result.returncode}")
        log(f"{method} {device} L={length} batch {index} FAILED (exit {result.returncode}): "
            + " | ".join(log_path.read_text().splitlines()[-3:]))
        return
    row = read_rows(part)[0]
    write_rows(costs, [row])
    part.unlink()
    fits[key] = int(row["batch_size"])
    log(f"{method} {device} L={length} batch {index}: {float(row['time_s']) / int(row['batch_size']):.3g} s/seq, "
        f"batch size {row['batch_size']}, {row['mode']}, peak RAM {row['peak_ram_gb']} GB, "
        f"peak GPU {row['peak_vram_gb']} GB")


search = "msat" in args.methods and not args.synthetic_msa
warmed_up = False
steps = [("onehot", "cpu")] if "onehot" in args.methods else []
steps += [(m, d) for d in args.devices for m in ["esm2", "prott5", "msat"] if m in args.methods]
for index in range(args.batches):
    for length in sorted(args.lengths):
        if search and length <= 1022 and ("hhblits", "cpu", length, index) not in done:
            if not warmed_up:
                log("HHblits warm-up query (not recorded), so the database index is in the page cache")
                warm = a3m_root / "warmup"
                warm.mkdir(parents=True, exist_ok=True)
                hhblits_one_by_one(read_fasta(query_dir / f"L{length}.fasta")[:1], warm)
                shutil.rmtree(warm)
                warmed_up = True
            run_hhblits(length, index)
        for method, device in steps:
            if method == "msat" and length > 1022:
                continue  # PUNCH2 drops the MSA branch for longer proteins
            if (method, device, length, index) not in done:
                run_embedding(method, device, length, index)
    log(f"round {index + 1}/{args.batches} done: one more batch at every length")

config["finished"] = datetime.now().isoformat()
config["failures"] = failures
(run_dir / "config.json").write_text(json.dumps(config, indent=2))
log(f"done, {len(failures)} failed steps" + "".join(f"\n  {f}" for f in failures))
log(f"results in {costs}; open analyze.ipynb to plot them")
sys.exit(1 if failures else 0)
