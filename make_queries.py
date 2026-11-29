import argparse
import random
from pathlib import Path

from common import read_fasta

parser = argparse.ArgumentParser()
parser.add_argument("fasta")
parser.add_argument("--lengths", type=int, nargs="+", default=[256, 512, 1000])
parser.add_argument("--n", type=int, default=128)
parser.add_argument("--out", default="queries")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

records = [(name.split("|")[1] if "|" in name else name, seq) for name, seq in read_fasta(args.fasta)]

random.seed(args.seed)
Path(args.out).mkdir(exist_ok=True)
for L in args.lengths:
    pool = [(name, seq) for name, seq in records if len(seq) >= L]
    with open(f"{args.out}/L{L}.fasta", "w") as f:
        for name, seq in random.sample(pool, args.n):
            seq = "".join(c if c in "ACDEFGHIKLMNPQRSTVWY" else "X" for c in seq[:L])
            f.write(f">{name}\n{seq}\n")
    print(f"L={L}: {args.n} sequences sampled from {len(pool)}")
