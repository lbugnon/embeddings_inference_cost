"""Cost of one batch of one embedding method at one sequence length on one device. Called by run.py.

Each call is a fresh process. It loads the model (fp16 on GPU, fp32 on CPU), embeds one
sequence to warm up, then embeds batch --batch: the first --batch-size sequences of
queries[batch * stride : (batch + 1) * stride]. If it does not fit in memory, the batch size is
halved and the batch tried again. Writes one CSV row, with peak RAM and GPU memory reset just
before the batch.
"""
import argparse
import gc
import resource
import string
import time
from pathlib import Path

import numpy as np

from common import cpu_seconds, peak_ram_gb, ram_gb, read_fasta, reset_peak_ram, sig, write_rows

parser = argparse.ArgumentParser()
parser.add_argument("method", choices=["onehot", "esm2", "prott5", "msat"])
parser.add_argument("--length", type=int, required=True)
parser.add_argument("--batch", type=int, default=0, help="batch index")
parser.add_argument("--batch-size", type=int, default=128, help="sequences to try (halved if out of memory)")
parser.add_argument("--stride", type=int, default=128, help="full batch size: batch k starts at k * stride")
parser.add_argument("--device", default="cuda", help="ignored for onehot (always cpu)")
parser.add_argument("--msa-depth", type=int, default=128, help="MSA rows kept by greedy_select")
parser.add_argument("--a3m-dir", help="HHblits MSAs: <a3m-dir>/L<length>/<name>.a3m")
parser.add_argument("--synthetic-msa", action="store_true", help="random MSAs (no MSA search)")
parser.add_argument("--queries", required=True, help="folder with L<length>.fasta")
parser.add_argument("--out", required=True)
args = parser.parse_args()

if args.method == "onehot":
    args.device = "cpu"
if args.method == "msat" and args.length > 1022:
    raise SystemExit("MSA Transformer accepts up to 1022 residues")
cuda = args.device.startswith("cuda")
dtype = "fp16" if cuda else "fp32"
if not cuda:
    # A CPU batch that does not fit in free RAM should fail (and be halved), not swap.
    free = next(int(l.split()[1]) * 1024 for l in open("/proc/meminfo") if l.startswith("MemAvailable"))
    resource.setrlimit(resource.RLIMIT_AS, (free, free))

AA = "ACDEFGHIKLMNPQRSTVWY"
DELETE_INSERTIONS = str.maketrans(dict.fromkeys(string.ascii_lowercase + ".*"))


def synthetic_msa(seq, depth):
    rng = np.random.default_rng(0)
    msa = [("query", seq)]
    for i in range(depth - 1):
        row = np.array(list(seq))
        mutated = rng.random(len(seq)) < 0.3
        row[mutated] = rng.choice(list(AA + "-"), mutated.sum())
        msa.append((f"row{i}", "".join(row)))
    return msa


def greedy_select(msa, num_seqs):
    """Same as PUNCH2 (deemeng/embedding) and the ESM examples."""
    from scipy.spatial.distance import cdist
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
    """Returns (selected MSA, depth of the full MSA)."""
    if args.synthetic_msa:
        msa = synthetic_msa(seq, args.msa_depth)
        return msa, len(msa)
    msa = read_fasta(f"{args.a3m_dir}/L{args.length}/{name}.a3m")
    msa = [(n, s.translate(DELETE_INSERTIONS)) for n, s in msa]
    return greedy_select(msa, args.msa_depth), len(msa)


if args.method != "onehot":
    import torch
    torch.set_grad_enabled(False)
    torch_dtype = torch.float16 if cuda else torch.float32
else:
    torch = None


def load_onehot():
    index = np.full(256, len(AA), dtype=np.int64)  # anything else (X) -> 21st column
    for i, aa in enumerate(AA):
        index[ord(aa)] = i
    eye = np.eye(len(AA) + 1, dtype=np.float32)

    def embed(batch):
        return [eye[index[np.frombuffer(seq.encode(), np.uint8)]] for _, seq in batch], {}

    return embed, None


def load_esm2():
    import esm
    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    model = model.eval().to(args.device, torch_dtype)
    converter = alphabet.get_batch_converter()

    def embed(batch):
        _, _, tokens = converter(batch)
        out = model(tokens.to(args.device), repr_layers=[33])
        return out["representations"][33][:, 1:-1].cpu(), {}

    return embed, model


def load_prott5():
    # Half-precision encoder-only checkpoint, as recommended by the ProtTrans authors
    # (cast to fp32 on CPU, as they also recommend).
    from transformers import T5EncoderModel, T5Tokenizer
    name = "Rostlab/prot_t5_xl_half_uniref50-enc"
    tokenizer = T5Tokenizer.from_pretrained(name, do_lower_case=False)
    model = T5EncoderModel.from_pretrained(name, torch_dtype=torch_dtype).eval().to(args.device)

    def embed(batch):
        inputs = tokenizer([" ".join(seq) for _, seq in batch], padding="longest", return_tensors="pt")
        out = model(**inputs.to(args.device))
        return out.last_hidden_state[:, :-1].cpu(), {}

    return embed, model


def load_msat():
    import esm
    model, alphabet = esm.pretrained.esm_msa1b_t12_100M_UR50S()
    model = model.eval().to(args.device, torch_dtype)
    converter = alphabet.get_batch_converter()

    def embed(batch):
        start = time.perf_counter()
        msas = [get_msa(name, seq) for name, seq in batch]
        msa_s = time.perf_counter() - start
        _, _, tokens = converter([msa for msa, _ in msas])
        out = model(tokens.to(args.device), repr_layers=[12])
        depth = float(np.median([d for _, d in msas]))
        return out["representations"][12][:, :, 1:].mean(1).cpu(), {"msa_s": msa_s, "msa_depth": depth}

    return embed, model


def sync():
    if cuda:
        torch.cuda.synchronize()


def run_batch(index, batch):
    reset_peak_ram()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    cpu_start = cpu_seconds()
    start = time.perf_counter()
    _, info = embed(batch)
    sync()
    time_s = time.perf_counter() - start
    cpu_s = cpu_seconds() - cpu_start
    msa_s = info.get("msa_s", 0.0)
    return {
        "method": args.method, "device": args.device.split(":")[0], "mode": dtype,
        "threads": torch.get_num_threads() if torch else 1,
        "length": args.length, "batch_size": len(batch), "batch": index,
        "time_s": sig(time_s), "cpu_s": sig(cpu_s), "msa_s": sig(msa_s), "model_s": sig(time_s - msa_s),
        "peak_ram_gb": round(peak_ram_gb(), 3),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if cuda else 0,
        "msa_depth": info.get("msa_depth", ""),
    }


def is_oom(error):
    # With an NVIDIA driver/library version mismatch (driver updated, not rebooted yet), PyTorch
    # raises an NVML assert from the caching allocator instead of the usual CUDA OOM error.
    # It only calls NVML on that path, and CUDA keeps working afterwards.
    message = str(error)
    return (isinstance(error, MemoryError) or "out of memory" in message or "can't allocate memory" in message
            or ("nvmlInit" in message and "CUDACachingAllocator" in message))


seqs = read_fasta(f"{args.queries}/L{args.length}.fasta")
first = args.batch * args.stride
seqs_needed = seqs[first: first + args.batch_size]
assert len(seqs_needed) == args.batch_size, f"not enough sequences in {args.queries}/L{args.length}.fasta"
if args.method == "msat" and not args.synthetic_msa:
    missing = [n for n, _ in seqs_needed if not Path(f"{args.a3m_dir}/L{args.length}/{n}.a3m").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} a3m files missing in {args.a3m_dir}/L{args.length}, e.g. {missing[:3]}")

start = time.perf_counter()
embed, model = {"onehot": load_onehot, "esm2": load_esm2, "prott5": load_prott5, "msat": load_msat}[args.method]()
sync()
load = {"load_s": round(time.perf_counter() - start, 2), "base_ram_gb": round(ram_gb(), 3),
        "base_vram_gb": round(torch.cuda.memory_allocated() / 1e9, 3) if cuda else 0}

out, _ = embed(seqs_needed[:1])  # warm-up, not recorded
sync()
if dtype == "fp16" and not torch.isfinite(out).all():
    print("WARNING: fp16 output has inf/NaN, switching to fp32")
    model.float()
    dtype = "fp32"

size = args.batch_size
while True:
    try:
        row = run_batch(args.batch, seqs_needed[:size])
        break
    except (RuntimeError, MemoryError) as error:
        if not is_oom(error) or size == 1:
            raise
    print(f"batch size {size} does not fit in memory, trying {size // 2}")
    size //= 2
    gc.collect()
    if cuda:
        torch.cuda.empty_cache()

print(row)
write_rows(args.out, [{**row, **load}], append=False)
