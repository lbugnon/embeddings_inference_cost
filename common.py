import csv
import gzip
import resource
from pathlib import Path

# Columns of results/<run>/costs.csv. One row per batch.
FIELDS = [
    "method",           # onehot, esm2, prott5, msat, hhblits
    "device",
    "mode",             # models: fp16 / fp32; hhblits: omp (batched) / sequential
    "threads", "length", "batch_size",
    "batch",            # 0 .. batches-1
    "time_s", "cpu_s",  # whole batch (wall time, CPU time of all threads)
    "msa_s", "model_s", # msat: a3m parsing + greedy_select / forward pass
    "peak_ram_gb", "peak_vram_gb",
    "msa_depth",        # msat, hhblits: median MSA depth in the batch
    "base_ram_gb", "base_vram_gb", "load_s",  # memory of the loaded model, loading time
    "exit_code",        # hhblits
]


def read_fasta(path):
    records = []
    opener = gzip.open if str(path).endswith(".gz") else open
    for line in opener(path, "rt"):
        line = line.strip()
        if line.startswith(">"):
            records.append([line[1:].split()[0], ""])
        elif records:
            records[-1][1] += line
    return [tuple(r) for r in records]


def write_rows(path, rows, append=True):
    path = Path(path)
    header = not (append and path.exists())
    with open(path, "a" if append else "w", newline="") as f:
        writer = csv.DictWriter(f, FIELDS, restval="")
        if header:
            writer.writeheader()
        writer.writerows(rows)


def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def sig(x, digits=4):
    """Round to significant digits, so tiny times (onehot) are not rounded to 0."""
    return float(f"{x:.{digits}g}")


def _status_kb(field):
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(field + ":"):
                return int(line.split()[1])
    raise RuntimeError(f"{field} not found in /proc/self/status")


def ram_gb():
    """Current resident memory (RSS) of this process, in GB."""
    return _status_kb("VmRSS") / 1e6


def peak_ram_gb():
    """Peak RSS of this process since the last reset_peak_ram(), in GB."""
    return _status_kb("VmHWM") / 1e6


def reset_peak_ram():
    """Reset the kernel peak-RSS counter (VmHWM) of this process to its current RSS. Linux >= 4.0."""
    with open("/proc/self/clear_refs", "w") as f:
        f.write("5")


def cpu_seconds():
    """User + system CPU time of this process (all threads)."""
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_utime + usage.ru_stime


def physical_cores():
    cores = set()
    physical = core = None
    for line in open("/proc/cpuinfo"):
        if line.startswith("physical id"):
            physical = line.split(":")[1].strip()
        elif line.startswith("core id"):
            core = line.split(":")[1].strip()
        elif not line.strip():
            cores.add((physical, core))
    return len(cores) or 1
