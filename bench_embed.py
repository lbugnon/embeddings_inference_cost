import argparse
import resource
import string
import time

import numpy as np
import torch
from scipy.spatial.distance import cdist

from common import append_row, read_fasta

parser = argparse.ArgumentParser()
parser.add_argument("method", choices=["esm2", "prott5", "msat"])
parser.add_argument("--length", type=int, required=True)
parser.add_argument("--n", type=int, required=True)
parser.add_argument("--batch-size", type=int, default=8)
parser.add_argument("--device", default="cuda")
parser.add_argument("--msa-depth", type=int, default=128)
parser.add_argument("--a3m-dir")
parser.add_argument("--queries", default="queries")
parser.add_argument("--out", default="results/embed.csv")
args = parser.parse_args()

torch.set_grad_enabled(False)
if args.method == "msat":
    args.batch_size = 1

AA = list("ACDEFGHIKLMNPQRSTVWY-")
DELETE_INSERTIONS = str.maketrans(dict.fromkeys(string.ascii_lowercase + ".*"))


def synthetic_msa(seq, depth):
    rng = np.random.default_rng(0)
    msa = [("query", seq)]
    for i in range(depth - 1):
        row = np.array(list(seq))
        mutated = rng.random(len(seq)) < 0.3
        row[mutated] = rng.choice(AA, mutated.sum())
        msa.append((f"row{i}", "".join(row)))
    return msa


def greedy_select(msa, num_seqs):
    if len(msa) <= num_seqs:
        return msa
    array = np.array([list(seq) for _, seq in msa], dtype=np.bytes_).view(np.uint8)
    all_indices = np.arange(len(msa))
    indices = [0]
    pairwise_distances = np.zeros((0, len(msa)))
    for _ in range(num_seqs - 1):
        dist = cdist(array[indices[-1:]], array, "hamming")
        pairwise_distances = np.concatenate([pairwise_distances, dist])
        shifted_distance = np.delete(pairwise_distances, indices, axis=1).mean(0)
        index = np.delete(all_indices, indices)[np.argmax(shifted_distance)]
        indices.append(index)
    return [msa[i] for i in sorted(indices)]


def get_msa(name, seq):
    if args.a3m_dir is None:
        return synthetic_msa(seq, args.msa_depth)
    msa = read_fasta(f"{args.a3m_dir}/L{args.length}/{name}.a3m")
    msa = [(n, s.translate(DELETE_INSERTIONS)) for n, s in msa]
    return greedy_select(msa, args.msa_depth)


def load_esm2():
    import esm
    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    model = model.eval().to(args.device)
    converter = alphabet.get_batch_converter()

    def embed(batch):
        _, _, tokens = converter(batch)
        out = model(tokens.to(args.device), repr_layers=[33])
        return out["representations"][33][:, 1:-1].cpu()

    return embed


def load_prott5():
    from transformers import T5EncoderModel, T5Tokenizer
    tokenizer = T5Tokenizer.from_pretrained("Rostlab/prot_t5_xl_uniref50", do_lower_case=False)
    model = T5EncoderModel.from_pretrained("Rostlab/prot_t5_xl_uniref50").eval().to(args.device)

    def embed(batch):
        inputs = tokenizer([" ".join(seq) for _, seq in batch], padding=True, return_tensors="pt")
        out = model(**inputs.to(args.device))
        return out.last_hidden_state[:, :-1].cpu()

    return embed


def load_msat():
    import esm
    model, alphabet = esm.pretrained.esm_msa1b_t12_100M_UR50S()
    model = model.eval().to(args.device)
    converter = alphabet.get_batch_converter()

    def embed(batch):
        name, seq = batch[0]
        _, _, tokens = converter([get_msa(name, seq)])
        out = model(tokens.to(args.device), repr_layers=[12])
        return out["representations"][12][:, :, 1:].mean(1).cpu()

    return embed


def sync():
    if args.device.startswith("cuda"):
        torch.cuda.synchronize()


seqs = read_fasta(f"{args.queries}/L{args.length}.fasta")[: args.n]
assert len(seqs) == args.n, f"only {len(seqs)} sequences in queries/L{args.length}.fasta"

start = time.perf_counter()
embed = {"esm2": load_esm2, "prott5": load_prott5, "msat": load_msat}[args.method]()
sync()
load_s = time.perf_counter() - start

embed(seqs[:1])
sync()
if args.device.startswith("cuda"):
    torch.cuda.reset_peak_memory_stats()

start = time.perf_counter()
for i in range(0, args.n, args.batch_size):
    embed(seqs[i : i + args.batch_size])
sync()
embed_s = time.perf_counter() - start

row = {
    "method": args.method,
    "length": args.length,
    "n": args.n,
    "batch_size": args.batch_size,
    "device": args.device.split(":")[0],
    "msa": ("hhblits" if args.a3m_dir else "synthetic") if args.method == "msat" else "",
    "load_s": round(load_s, 2),
    "embed_s": round(embed_s, 3),
    "peak_ram_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2),
    "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if args.device.startswith("cuda") else 0,
}
append_row(args.out, row)
print(row)
