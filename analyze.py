import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--results", default="results")
parser.add_argument("--hhblits-jobs", type=int, default=5)
args = parser.parse_args()

COLORS = {"esm2": "#257de0", "punch2": "#f47230", "hhblits": "#00b894", "prott5": "#f2a600", "msat": "#ee7fac"}
pd.set_option("display.width", 160)

embed = pd.read_csv(f"{args.results}/embed.csv")
embed = embed[embed.msa.fillna("") != "hhblits"]
embed = embed.groupby(["method", "device", "length", "n"], as_index=False).mean(numeric_only=True)
embed["s_per_seq"] = embed.embed_s / embed.n

hh_path = Path(f"{args.results}/hhblits.csv")
hh = pd.read_csv(hh_path) if hh_path.exists() else None

print("\n## Seconds per sequence (largest N), model loading in seconds")
largest = embed.loc[embed.groupby(["method", "device", "length"]).n.idxmax()]
print(largest.pivot_table(index=["device", "length"], columns="method", values=["s_per_seq", "load_s"]).round(3))

if hh is not None:
    print(f"\n## HHblits per query ({hh.cpu.iloc[0]} threads)")
    print(hh.groupby("length").agg(median_s=("wall_s", "median"), max_s=("wall_s", "max"),
                                   peak_ram_gb=("peak_ram_gb", "max"), median_depth=("msa_depth", "median")))

gpu = embed[embed.device == "cuda"]
total = gpu.pivot_table(index=["length", "n"], columns="method", values="embed_s")
hh_median = hh.groupby("length").wall_s.median() if hh is not None else pd.Series(dtype=float)
total["hhblits"] = [hh_median.get(L, np.nan) * n / args.hhblits_jobs for L, n in total.index]
total["punch2"] = total.prott5 + total.msat + total.hhblits.fillna(0)
total["punch2/esm2"] = total.punch2 / total.esm2
print(f"\n## Total seconds for N sequences on GPU (HHblits: {args.hhblits_jobs} parallel jobs, model loading excluded)")
print(total.round(2))

mem = gpu.groupby(["length", "method"])[["peak_ram_gb", "peak_vram_gb"]].max().unstack("method")
memory = pd.DataFrame({
    "esm2_ram": mem.peak_ram_gb.esm2,
    "punch2_ram": mem.peak_ram_gb[["prott5", "msat"]].max(axis=1),
    "esm2_vram": mem.peak_vram_gb.esm2,
    "punch2_vram": mem.peak_vram_gb[["prott5", "msat"]].max(axis=1),
})
if hh is not None:
    hh_ram = hh.groupby("length").peak_ram_gb.max() * args.hhblits_jobs
    memory["hhblits_ram"] = hh_ram
    memory["punch2_ram"] = memory[["punch2_ram", "hhblits_ram"]].max(axis=1)
print("\n## Peak memory in GB (PUNCH2 = largest of its stages)")
print(memory.round(2))

lengths = sorted(gpu.length.unique())
fig, axes = plt.subplots(1, len(lengths), figsize=(4.5 * len(lengths), 4), sharey=True)
for ax, L in zip(np.atleast_1d(axes), lengths):
    t = total.loc[L]
    for col in ["hhblits", "prott5", "msat"]:
        if t[col].notna().any():
            ax.plot(t.index, t[col], "--", lw=1.2, marker="o", ms=4, color=COLORS[col], label=col)
    for col in ["esm2", "punch2"]:
        ax.plot(t.index, t[col], lw=2, marker="o", ms=8, color=COLORS[col], label=col)
    ax.set(xscale="log", yscale="log", title=f"L = {L}", xlabel="N sequences")
    ax.grid(alpha=0.3)
np.atleast_1d(axes)[0].set_ylabel("total time on GPU (s)")
np.atleast_1d(axes)[0].legend()
fig.tight_layout()
fig.savefig(f"{args.results}/time.png", dpi=150)

fig, axes = plt.subplots(1, 2, figsize=(9, 4))
x = np.arange(len(memory))
for ax, kind in zip(axes, ["ram", "vram"]):
    ax.bar(x - 0.2, memory[f"esm2_{kind}"], 0.38, color=COLORS["esm2"], label="esm2")
    ax.bar(x + 0.2, memory[f"punch2_{kind}"], 0.38, color=COLORS["punch2"], label="punch2")
    ax.set(xticks=x, xticklabels=[f"L={L}" for L in memory.index], ylabel=f"peak {kind.upper()} (GB)")
    ax.grid(axis="y", alpha=0.3)
axes[0].legend()
fig.tight_layout()
fig.savefig(f"{args.results}/memory.png", dpi=150)
print(f"\nPlots saved to {args.results}/time.png and {args.results}/memory.png")
