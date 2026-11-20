"""Lion -- evolutionary-sign optimizer (Chen et al. 2023).

Implements Wen et al. (2025) Algorithm 3:
    g_hat = g / max(1, ||g||_2 / gnorm)
    m_hat = b1 m_{t-1} + (1-b1) g_hat        (drives the update)
    m_{t+1} = b2 m_{t-1} + (1-b2) g_hat      (stored momentum)
    w     <- w - lr * sign(m_hat) - lr * lambda * w
"""

from __future__ import annotations

import torch
from torch.optim import Optimizer

from .common import clip_scale, global_grad_norm


class Lion(Optimizer):
    def __init__(
        self,
        params,
        lr: float = 0.002,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,  # accepted for interface parity; not used by the rule
        weight_decay: float = 0.7,
        gnorm: float = 1.0,
    ):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, gnorm=gnorm)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        gnorm = global_grad_norm(self.param_groups)
        for group in self.param_groups:
            s = clip_scale(gnorm, group["gnorm"])
            lr = group["lr"]
            b1, b2 = group["betas"]
            wd = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.detach() * s
                state = self.state[p]
                if len(state) == 0:
                    state["m"] = torch.zeros_like(p)
                m = state["m"]
                m_hat = m.mul(b1).add_(g, alpha=1.0 - b1)  # (out-of-place: m untouched)
                m.mul_(b2).add_(g, alpha=1.0 - b2)         # stored momentum uses b2
                p.data.add_(torch.sign(m_hat), alpha=-lr)
                if wd != 0:
                    p.data.mul_(1.0 - lr * wd)
        return loss
