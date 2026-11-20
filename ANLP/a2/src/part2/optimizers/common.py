"""Shared helpers for the part-2 optimizers.

Wen et al. (2025), Algorithms 1-8, all fold global gradient clipping into the
update rule:  g_hat = g / max(1, ||g||_2 / gnorm)   (global norm over ALL
parameters). We compute the global norm once per step across every parameter
group and apply the scale to each parameter's gradient.
"""

from __future__ import annotations

import torch


def global_grad_norm(param_groups: list[dict]) -> float:
    total = 0.0
    for group in param_groups:
        for p in group["params"]:
            if p.grad is not None:
                total += float(p.grad.detach().float().pow(2).sum().item())
    return total ** 0.5


def clip_scale(norm: float, gnorm: float) -> float:
    """Multiplier s with g_eff = s * g implementing g / max(1, ||g||/gnorm).
    gnorm <= 0 means "no clipping"."""
    if gnorm is None or gnorm <= 0:
        return 1.0
    return 1.0 / max(1.0, norm / gnorm)
