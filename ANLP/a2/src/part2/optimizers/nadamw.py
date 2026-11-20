"""NadamW -- Nesterov-lookahead Adam with decoupled weight decay.

Implements Wen et al. (2025) Algorithm 2 (Dozat 2016 with AdamW decay):
    g_hat = g / max(1, ||g||_2 / gnorm)
    m_t   = b1 m_{t-1} + (1-b1) g_hat
    v_t   = b2 v_{t-1} + (1-b2) g_hat^2
    m_tilde = b1 m_t + (1-b1) g_hat            (Nesterov lookahead)
    m_hat = m_tilde / (1 - b1^t),  v_hat = v / (1 - b2^t)
    w     <- w - lr * m_hat / (sqrt(v_hat) + eps) - lr * lambda * w
"""

from __future__ import annotations

import torch
from torch.optim import Optimizer

from .common import clip_scale, global_grad_norm


class NadamW(Optimizer):
    def __init__(
        self,
        params,
        lr: float = 0.008,
        betas: tuple[float, float] = (0.95, 0.98),
        eps: float = 1e-25,
        weight_decay: float = 0.1,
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
            eps = group["eps"]
            wd = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.detach() * s
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)
                state["step"] += 1
                t = state["step"]
                m = state["m"]
                v = state["v"]
                m.mul_(b1).add_(g, alpha=1.0 - b1)
                v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                lookahead = m.mul(b1).add_(g, alpha=1.0 - b1)  # m_tilde = b1*m_t + (1-b1)*g
                m_hat = lookahead / (1.0 - b1**t)
                v_hat = v / (1.0 - b2**t)
                p.data.addcdiv_(m_hat, v_hat.sqrt() + eps, value=-lr)
                if wd != 0:
                    p.data.mul_(1.0 - lr * wd)
        return loss
