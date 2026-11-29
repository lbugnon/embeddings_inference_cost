# PUNCH2 vs ESM2: inference cost

Goal: compare the cost, in **time and memory (RAM / GPU memory)**, of computing per-residue
embeddings with **ESM2** against the features required by the **PUNCH2** proposal
(https://github.com/deemeng/punch2, features from https://github.com/deemeng/embedding):

| | ESM2 | PUNCH2 |
|---|---|---|
| Features | ESM2-650M, last layer (1280) | onehot (21) + ProtT5-XL (1024) + MSA Transformer (768) |
| Needs an MSA | no | yes: HHblits search, then 128 sequences picked by `greedy_select` |

The cost is measured for batches of N sequences that all have the same length L (256, 512, 1000).
We leave out onehot and both downstream predictor heads, since they cost next to nothing.

We use 1000 instead of 1024 because MSA Transformer only accepts up to 1022 residues. For
longer proteins PUNCH2 drops the MSA branch completely: no HHblits, no MSA Transformer.

## Install (adasinc)

```bash
conda create -n punch2 -c conda-forge -c bioconda python=3.11 hhsuite=3.3.0
conda activate punch2
pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cu121
pip install fair-esm==2.0.0 transformers==4.39.2 tokenizers==0.15.2 \
    sentencepiece==0.2.0 huggingface-hub==0.22.2 safetensors==0.4.2 \
    numpy==1.26.0 pandas==2.1.3 scipy matplotlib tqdm
```

These versions match `deemeng/embedding/requirements.txt`. Model weights download on first use
(about 14 GB in total, most of it ProtT5-XL).

HHblits database (52.5 GB download, about 206 GB unpacked). It is best placed on fast disk, for
example the NVMe once it is mounted:

```bash
mkdir -p /data/uniref30 && cd /data/uniref30
wget -qO- https://wwwuser.gwdg.de/~compbiol/uniclust/2023_02/UniRef30_2023_02_hhsuite.tar.gz | tar xz
```

## Run

```bash
wget https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/complete/uniprot_sprot.fasta.gz
python make_queries.py uniprot_sprot.fasta.gz            # queries/L256.fasta, L512.fasta, L1000.fasta

bash run_embed.sh                                         # ESM2, ProtT5, MSA-T on GPU and CPU (no database needed)
DB=/data/uniref30/UniRef30_2023_02 bash run_hhblits.sh    # HHblits + MSA-T with the real MSAs

python analyze.py                                         # tables + results/time.png, results/memory.png
```

Any FASTA can replace Swiss-Prot, for example the CAID3 / DisProt sequences. Disordered
proteins usually give shallower MSAs, so HHblits tends to be faster on them.

## What is measured

- `bench_embed.py`: one process per (method, L, N, device). It records the model loading time,
  the embedding time for N sequences (after one warm-up sequence), peak process RAM
  (`ru_maxrss`, which includes model loading) and peak GPU memory.
  By default MSA Transformer gets synthetic 128-row MSAs. The compute does not depend on the
  MSA content, only on its depth. `--a3m-dir` uses the real HHblits MSAs instead.
- `bench_hhblits.py`: wall time and peak RAM per query (`hhblits -n 3 -cpu 4`). The a3m files
  are kept in `results/a3m/` and reused for MSA Transformer.
- `analyze.py`: total time for N sequences, `esm2` vs `punch2 = hhblits + prott5 + msat`.
  HHblits uses the median time per query, divided by `--hhblits-jobs` (default 5, i.e. 5 parallel
  jobs × 4 threads on 20 cores). For PUNCH2, peak memory is the largest of its stages, because
  the stages run one after another. Model loading time is reported separately.

## Notes

- The `deemeng/embedding` code runs MSA Transformer on CPU. Here we run both CPU and GPU.
- PUNCH2 does not say which HHblits database or parameters it used. We use UniRef30_2023_02
  with `-n 3`.
- The first HHblits query pays for a cold disk cache. That is why the analysis uses the median.
