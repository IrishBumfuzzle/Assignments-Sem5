"""Evaluation for part 2: validation NLL/loss, generation BLEU (prompt =
chunk 1, reference = human chunk 2, plus a side comparison against the
gpt-4o continuation), and the dynamics/final-comparison plots.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..utils import corpus_bleu, tokenize_words
from . import data as D


@torch.no_grad()
def val_loss(model, eval_blocks: np.ndarray, batch_size: int = 16, device=None) -> float:
    """Mean NLL (natural units) over the fixed eval blocks, teacher-forced."""
    model.eval()
    if device is None:
        device = next(model.parameters()).device
    nll_sum, tok = 0.0, 0
    n_ctx = eval_blocks.shape[1]
    for i in range(0, len(eval_blocks), batch_size):
        chunk = torch.from_numpy(eval_blocks[i : i + batch_size]).long().to(device)
        loss, _, _ = model(chunk, chunk)  # labels = input ids (no -100 needed: dense)
        nll_sum += float(loss.item()) * chunk.size(0) * n_ctx
        tok += chunk.size(0) * n_ctx
    return nll_sum / max(tok, 1)


@torch.no_grad()
def bleu_continuation(
    model,
    tokenizer,
    samples: list[dict],
    max_new_tokens: int,
    batch_size: int = 16,
    logger=None,
) -> dict:
    """Generate continuations from chunk-1 prompts; BLEU vs human chunk 2
    (main metric) and vs the gpt-4o continuation (side comparison)."""
    from ..part1.eval import generate_batch

    model.eval()
    hyps = generate_batch(model, tokenizer, [s["prompt"] for s in samples],
                          max_new_tokens, batch_size=batch_size, logger=logger,
                          max_prompt_len=model.config.N_ctx - max_new_tokens)

    def span(text: str) -> str:
        # Score against the reference's first max_new_tokens BPE tokens: a
        # ~480-word chunk_2 vs a <=128-token hypothesis pins the brevity
        # penalty near its floor and hides every difference in precision.
        return tokenizer.decode(tokenizer.encode(text).ids[:max_new_tokens])

    bleu_human = corpus_bleu(
        [tokenize_words(h) for h in hyps],
        [tokenize_words(span(s["reference"])) for s in samples],
        max_n=4, smooth=True,
    )
    has_llm = any(s.get("llm_reference") for s in samples)
    bleu_llm = None
    if has_llm:
        bleu_llm = corpus_bleu(
            [tokenize_words(h) for h in hyps],
            [tokenize_words(span(s["llm_reference"])) for s in samples],
            max_n=4, smooth=True,
        )
    if logger:
        logger.info("BLEU vs human chunk2 = %.3f%s", 100 * bleu_human,
                    f" | vs {D.LLM_REF_MODEL} = {100 * bleu_llm:.3f}" if bleu_llm is not None else "")
    out = {"bleu": bleu_human, "bleu_100": 100 * bleu_human}
    if bleu_llm is not None:
        out["bleu_llm_100"] = 100 * bleu_llm
    return out


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------


def plot_dynamics(csv_path: str | Path, out_path: str | Path, optimizer: str):
    """Loss / BLEU / tokens-per-second vs tokens seen, from the dynamics CSV."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = list(csv.DictReader(open(csv_path)))
    if not rows:
        return None
    toks = [float(r["tokens_seen"]) for r in rows]
    loss = [float(r["val_loss"]) for r in rows]
    bleu = [float(r["bleu_100"]) for r in rows]
    tps = [float(r["tokens_per_sec"]) for r in rows]

    fig, axes = plt.subplots(3, 1, figsize=(8, 9), sharex=True)
    axes[0].plot(toks, loss, "-o")
    axes[0].set_title(f"{optimizer}: validation loss vs tokens")
    axes[0].set_ylabel("val loss (NLL)")
    axes[1].plot(toks, bleu, "-o")
    axes[1].set_ylabel("BLEU vs human (0-100)")
    axes[2].plot(toks, tps, "-o")
    axes[2].set_ylabel("tokens/sec")
    axes[2].set_xlabel("tokens seen")
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def plot_final_comparison(results: dict[str, dict], out_path: str | Path):
    """Bar chart of final val loss / BLEU / avg tokens-per-sec per optimizer."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(results.keys())
    loss = [results[n]["val_loss"] for n in names]
    bleu = [results[n]["bleu_100"] for n in names]
    tps = [results[n]["avg_tokens_per_sec"] for n in names]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    axes[0].bar(names, loss)
    axes[0].set_title("Final validation loss (lower better)")
    axes[1].bar(names, bleu)
    axes[1].set_title("Final BLEU vs human chunk 2 (higher better)")
    axes[2].bar(names, tps)
    axes[2].set_title("Avg tokens/sec")
    for ax in axes:
        ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path
