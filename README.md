# Embedding inference cost vs sequence length

Goal: measure the full cost, in **time and memory (RAM / GPU memory)**, of computing per-residue
embeddings with each method, as a function of sequence length. The methods are the ones used by
**ESM2** and by the **PUNCH2** proposal (https://github.com/deemeng/punch2, features from
https://github.com/deemeng/embedding):

| Embedding | Dim | What its cost includes |
|---|---|---|
| onehot | 21 | encoding (CPU) |
| esm2 | 1280 | ESM2-650M forward pass, last layer |
| prott5 | 1024 | ProtT5-XL encoder forward pass |
| msat | 768 | HHblits search + a3m parsing + `greedy_select` (128 rows) + MSA Transformer forward pass |

PUNCH2 = onehot + ProtT5 + MSA Transformer. It appears as a derived column in the analysis.

Each model runs on GPU and on CPU, at L = 100, 250, 500, 750 and 1000 residues. Every method
(HHblits included) gets the same sequences: 5 batches of 128 per length. If a batch of 128 does
not fit in memory, that step halves the batch size until it fits, and the batch size used is
recorded.

L stops at 1000 because MSA Transformer only accepts up to 1022 residues. For longer proteins
PUNCH2 drops the MSA branch completely: no HHblits, no MSA Transformer. ESM2 and ProtT5 can
run longer (`--lengths ... 1500 2000`), and msat is skipped above 1022.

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
(ESM2-650M 2.5 GB, ProtT5-XL half-precision encoder 2.4 GB, MSA Transformer 0.4 GB).
`analyze.ipynb` only needs pandas and matplotlib, so any Jupyter kernel that has them works.

Input data goes in `data/` (gitignored). HHblits database: 70.6 GB download, about 206 GB
unpacked. `data/` can be a symlink to fast disk, for example the NVMe once it is mounted.

```bash
mkdir -p data/uniref30 && cd data/uniref30
wget -qO- https://wwwuser.gwdg.de/~compbiol/uniclust/2023_02/UniRef30_2023_02_hhsuite.tar.gz | tar xz
cd ../..
wget -P data https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/complete/uniprot_sprot.fasta.gz
```

## Run

```bash
python run.py               # everything, one step after another, into a new results/<date-time>/
```

Then open `analyze.ipynb`. By default it reads the latest run, or set `RUN` in its second cell.
It shows the tables (one column per embedding) and saves `summary.csv` and `cost_vs_length.png`
in the run folder.

Each run gets its own folder, and nothing is ever appended to or mixed with another run:

```
results/20261130-090000/
  config.json   settings, hardware, package and HHblits versions, git commit, failed steps
  costs.csv     every measurement of the run, one row per batch (the only output)
  run.log       progress
  queries/      the sampled sequences, cut to each length
  a3m/          HHblits MSAs
  logs/         output of every step
```

Useful options: `--batch-size` (default 128), `--batches` (default 5), `--lengths`,
`--methods`, `--devices`, `--name <tag>` (added to the folder name), `--fasta` (any FASTA, for
example CAID3 / DisProt sequences; disordered proteins usually give shallower MSAs, so HHblits
tends to be faster on them), `--synthetic-msa` (no database: random 128-row MSAs, so the MSA
search cost is missing). If a run stops halfway, `python run.py --resume results/<run>` runs the
missing batches with the settings stored in that run. If one HHblits batch's time is invalid (for example, the machine was
paused), `python redo_hhblits_batch.py results/<run> --length L --batch k --reason "..."`
re-measures it and replaces its row; the old row is kept in `config.json`.

## What is measured

`run.py` runs these steps one after another, in rounds: round k runs batch k at every length
(shortest first), so after the first round there is one point per length, and every round adds
one more. Each batch is written to `costs.csv` as soon as it finishes, so the notebook can plot
the run while it is going. Nothing runs in parallel with anything else:

1. **Queries**: batch size × batches (640) Swiss-Prot proteins per length (seed 0). They are
   whole proteins of L to 1.1·L residues (`--length-slack`), trimmed to exactly L, so their MSAs
   look like those of real proteins of that length, not of fragments of longer ones. Batch k is
   always the same sequences, for every method.
2. **HHblits**: each batch is one `hhblits_omp` call over its queries, with 12 threads (one
   query per thread, 12 at a time). If `hhblits_omp` fails, the rest runs one query at a time
   with `hhblits -cpu 12`, and the `mode` column says so. One untimed query runs first so the
   database index is in the page cache. Parameters follow the MSA Transformer authors: HHblits
   defaults except `-n 3` (Rao et al. 2021, appendix A.2). The PUNCH2 paper only says it
   searched UniRef30 with HHblits.
3. **Embeddings**: every (method, device, length, batch) in its own process (`bench_embed.py`),
   so memory never carries over between steps. One untimed sequence warms up, then the batch.
   - Precision: fp16 on GPU, fp32 on CPU. For ProtT5 this is what its authors recommend, with
     their half-precision encoder checkpoint (`Rostlab/prot_t5_xl_half_uniref50-enc`). For ESM2
     and MSA Transformer, fp16 on GPU is standard practice. If fp16 gives inf/NaN, the step
     switches to fp32 and records it. PUNCH2's own code runs ProtT5 in fp32 and MSA
     Transformer on CPU.
   - Out of memory: on GPU, a CUDA out-of-memory error. On CPU, the process may only use the
     RAM that was free when it started, so a batch that does not fit fails instead of swapping.
     Either way the batch size is halved and the batch tried again; later batches of that
     method, device and length start from the size that fitted. A smaller batch k is the first
     sequences of the full batch k, so its MSAs already exist.
   - `greedy_select` to 128 MSA rows, as in PUNCH2.

Every batch is one row with wall time, CPU time, peak RAM and peak GPU memory. The peak counters
are reset before each batch (RAM through `/proc/self/clear_refs`, so Linux only), so model
loading never ends up in them. For msat, the time to read the a3m files and run `greedy_select`
is kept apart from the forward pass. Model loading time and the memory of the loaded model
(`base_ram_gb`, `base_vram_gb`) are stored too, and reported separately.

In the notebook, time per sequence is batch time / batch size, the median over the batches.
Memory is the peak for a whole batch. The msat stages run one after another, so its time is
their sum and its RAM the largest of them. HHblits always runs on CPU, so for msat on GPU only
the forward pass is on the GPU. onehot also always runs on CPU, and its numbers are reused in
the GPU tables.

## Notes

- PUNCH2 does not say which HHblits database version it used. We use UniRef30_2023_02.
- Peak RAM is the RSS of the whole process: Python, libraries, CUDA context and model weights,
  plus what the batch adds. HHblits reads the database through mmap, so its peak RSS includes
  the database pages it touched. The kernel can drop those pages under memory pressure, but
  HHblits then runs slower.
