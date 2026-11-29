#!/bin/bash
set -e
DB=${DB:-/data/uniref30/UniRef30_2023_02}
N=${N:-20}

for L in 256 512 1000; do
    python bench_hhblits.py --length $L --n $N --db $DB --cpu 4
    python bench_embed.py msat --length $L --n $N --device cuda --a3m-dir results/a3m
done
