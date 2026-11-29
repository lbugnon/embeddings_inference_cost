import csv
import gzip
from pathlib import Path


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


def append_row(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if new:
            writer.writeheader()
        writer.writerow(row)
