"""Plots for part 1:
  1. expert_usage_heatmap.png -- per-layer expert activation per source
     language (the language-specialization deliverable).
  2. variant_metrics.png -- BLEU / target-ppl per FFN variant (bar charts).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def expert_usage_heatmap(usage: dict, out_path: str | Path, title: str = "Expert usage per input language"):
    """usage: output of eval.collect_expert_usage --
    {"usage": {lang: (n_layers, n_experts) float tensor}, ...}

    Draws one row per layer; within a layer, one column per expert. Each panel
    shows the fraction of (token, slot) activations that went to each expert,
    side by side for the source languages, so specialization (e.g. expert 3
    mostly vi, expert 1 mostly ja) is directly readable.
    """
    n_layers = usage["n_layers"]
    n_experts = usage["n_experts"]
    langs = sorted(usage["usage"].keys())

    fig, axes = plt.subplots(n_layers, 1, figsize=(max(8, n_experts * 1.6), 2.2 * n_layers + 2))
    if n_layers == 1:
        axes = [axes]
    for l, ax in enumerate(axes):
        data = [usage["usage"][lang][l].numpy() / usage["usage"][lang][l].numpy().sum() for lang in langs]
        x = range(n_experts)
        width = 0.8 / len(langs)
        for k, lang in enumerate(langs):
            ax.bar([xi + (k - (len(langs) - 1) / 2) * width for xi in x], data[k], width=width, label=lang)
        ax.set_title(f"Layer {l}")
        ax.set_ylabel("frac. tokens")
        ax.set_xticks(list(x))
        if l == n_layers - 1:
            ax.set_xlabel("expert index (routed first, shared last)")
            ax.legend()
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def variant_metrics(metrics_by_variant: dict[str, dict], out_path: str | Path):
    """metrics_by_variant: {variant_name: {"bleu_100": float, "ppl": float, ...}}"""
    variants = list(metrics_by_variant.keys())
    bleu = [metrics_by_variant[v].get("bleu_100", 0.0) for v in variants]
    ppl = [metrics_by_variant[v].get("ppl", 0.0) for v in variants]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.bar(variants, bleu)
    ax1.set_title("Corpus BLEU (0-100)")
    ax1.set_ylabel("BLEU")
    ax1.tick_params(axis="x", rotation=20)
    ax2.bar(variants, ppl)
    ax2.set_title("Target-region perplexity (lower is better)")
    ax2.set_ylabel("ppl")
    ax2.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path
