#!/usr/bin/env python3
"""Generate the report's figures from results/ (companion to make_tables.py).

    python report/make_figures.py

Writes into report/figures/:
  part1_curves.png          target ppl + BLEU vs tokens, five FFN variants (final, lr 2.8e-3)
  part1_curves_lr8e-3.png   same for the superseded lr 0.008 runs (results/part1)
  part1_heatmaps.png        per-layer expert-usage heatmaps, vi vs ja (final runs)
  part2_full_overlay.png    val loss + BLEU vs tokens, all optimizers, full corpus (final)
  part2_b32_overlay.png     same on the human subset, batch 32
  part2_b256_overlay.png    same on the human subset, batch 256 (the sweep comparison)
"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
P1_RUN = "part1_lr2p8e-3"   # final Part 1 runs (results/part1 = superseded lr 0.008)
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)

# Fixed categorical order (never cycled); colour follows the entity.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

P1 = ["dense", "moe_top1", "moe_top2", "moe_shared1_routed1", "moe_top2_wide"]
P1_LABEL = {
    "dense": "1. Dense MLP", "moe_top1": "2. 4e top-1", "moe_top2": "3. 4e top-2",
    "moe_shared1_routed1": "4. 1 shared + 3 routed", "moe_top2_wide": "5. 4e top-2 wide",
}
P2 = ["adamw", "nadamw", "lion", "muon", "sophia"]
P2_LABEL = {"adamw": "AdamW", "nadamw": "NAdamW", "lion": "Lion",
            "muon": "Muon", "sophia": "Sophia"}

plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "savefig.dpi": 200, "savefig.bbox": "tight",
})


def read_csv(p):
    return list(csv.DictReader(open(p)))


def line(ax, x, y, color, label):
    ax.plot(x, y, color=color, lw=2, marker="o", ms=4,
            markeredgecolor="white", markeredgewidth=0.8, label=label)


def part1_curves(run: str = P1_RUN, out: str = "part1_curves.png"):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.4))
    for i, v in enumerate(P1):
        p = ROOT / "results" / run / v / "history.csv"
        if not p.exists():
            continue
        rows = read_csv(p)[1:]  # drop step-0
        x = [int(r["tokens_seen"]) / 1e6 for r in rows]
        line(a1, x, [float(r["ppl"]) for r in rows], SERIES[i], P1_LABEL[v])
        line(a2, x, [float(r["bleu_100"]) for r in rows], SERIES[i], P1_LABEL[v])
    a1.set_yscale("log")
    a1.set_title("Target-region perplexity (log scale, lower is better)")
    a2.set_title("Test BLEU (0-100, higher is better)")
    for a in (a1, a2):
        a.set_xlabel("training tokens (M)")
    a1.set_ylabel("perplexity")
    a2.set_ylabel("BLEU")
    a2.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / out)
    plt.close(fig)
    print(f"  wrote figures/{out}")


def part1_heatmaps():
    import torch

    variants = [v for v in P1 if (ROOT / "results" / P1_RUN / v / "expert_usage.pt").exists()]
    fig, axes = plt.subplots(2, 4, figsize=(13, 7.2), sharey=True)
    im = None
    for col, v in enumerate(variants):
        u = torch.load(ROOT / "results" / P1_RUN / v / "expert_usage.pt", weights_only=False)
        nE = u["n_experts"]
        shared = v == "moe_shared1_routed1"
        for row, lang in enumerate(("vi", "ja")):
            m = u["usage"][lang].numpy().astype(np.float64)
            m = m / m.sum(1, keepdims=True)
            ax = axes[row, col]
            im = ax.imshow(m, cmap="Blues", vmin=0, vmax=0.6, aspect="auto")
            for l in range(m.shape[0]):
                for e in range(nE):
                    ax.text(e, l, f"{m[l, e]:.2f}", ha="center", va="center",
                            fontsize=9, color="white" if m[l, e] > 0.38 else INK)
            ax.set_xticks(range(nE))
            ax.set_xticklabels([("S" if shared and e == nE - 1 else f"E{e}")
                                for e in range(nE)])
            ax.set_yticks(range(m.shape[0]))
            ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            if row == 0:
                ax.set_title(P1_LABEL[v], fontsize=11)
            if col == 0:
                ax.set_ylabel(f"{'Vietnamese' if lang == 'vi' else 'Japanese'}\nlayer")
    cb = fig.colorbar(im, ax=axes, shrink=0.75, pad=0.02)
    cb.set_label("fraction of (token, slot) assignments")
    fig.savefig(OUT / "part1_heatmaps.png")
    plt.close(fig)
    print("  wrote figures/part1_heatmaps.png")


def part2_overlay(run: str, out: str, title: str):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.4))
    budget = 0.0
    for i, o in enumerate(P2):
        p = ROOT / "results" / run / o / "dynamics.csv"
        if not p.exists():
            continue
        rows = read_csv(p)
        x = [int(r["tokens_seen"]) / 1e6 for r in rows]
        budget = max(budget, x[-1])  # 1.0x = this run's own token budget
        line(a1, x, [float(r["val_loss"]) for r in rows], SERIES[i], P2_LABEL[o])
        line(a2, x, [float(r["bleu_100"]) for r in rows], SERIES[i], P2_LABEL[o])
    for a in (a1, a2):
        a.set_xlabel("training tokens (M)")
        a.set_xticks([budget * f for f in np.arange(0, 1.01, 0.2)])
        a.set_xticklabels([f"{f:.1f}x" for f in np.arange(0, 1.01, 0.2)])
        a.set_xlabel("fraction of dataset tokens")
    a1.set_ylim(top=8)
    a1.set_title(f"Validation loss (nats) - {title}")
    a2.set_title(f"Test BLEU vs human chunk 2 (0-100) - {title}")
    a1.set_ylabel("val loss")
    a2.set_ylabel("BLEU")
    a1.legend(loc="upper right", frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / out)
    plt.close(fig)
    print(f"  wrote figures/{out}")


if __name__ == "__main__":
    print("generating figures from results/ ...")
    part1_curves()
    part1_curves("part1", "part1_curves_lr8e-3.png")
    part1_heatmaps()
    part2_overlay("part2_full", "part2_full_overlay.png", "full corpus")
    part2_overlay("part2_b32", "part2_b32_overlay.png", "batch 32")
    part2_overlay("part2", "part2_b256_overlay.png", "batch 256")
    print("done")
