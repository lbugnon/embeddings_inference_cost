#!/bin/bash
set -e

for L in 256 512 1000; do
    for N in 1 8 32 128; do
        for M in esm2 prott5 msat; do
            python bench_embed.py $M --length $L --n $N --device cuda
        done
    done
    for M in esm2 prott5 msat; do
        python bench_embed.py $M --length $L --n 8 --device cpu
    done
done
