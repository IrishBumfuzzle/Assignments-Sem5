"""Muon -- MomentUm Orthogonalized by Newton-Schulz (Jordan et al. 2024).

Implements Wen et al. (2025) Algorithm 8:

Matrices in the transformer layers (2-D params, set via param groups with
``use_muon=True``):
    g_hat = g / max(1, ||g||_2 / gnorm)
    m_t   = beta m_{t-1} + g_hat
    u     = beta m_t + g_hat                     (Nesterov extrapolation)
    u     = NewtonSchulz(u, steps=5)
    s     = max(1, sqrt(rows(w) / cols(w)))
    w     <- w - lr * s * u - lr * lambda * w

LM head / embedding / LayerNorm (groups with ``use_muon=False``): AdamW rule
(Algorithm 1) with its own lr/betas/eps.

Newton-Schulz (Algorithm 8, as actually implemented in the Muon paper /
KellerJordan reference):
    X <- X / (||X|| + eps)
    transpose <- rows(X) > cols(X);  if transpose: X <- X^T
    for i in 1..5:
        A = X X^T
        B = -4.7750 A + 2.0315 A^2
        X <- 3.4445 X + B X
    if transpose: X <- X^T;  return X

NOTE on the paper's text: Wen et al. print "B = 3.4445 A - 4.7750 A^2 +
2.0315 A^3" in Algorithm 8. That literal form is a divergent iteration
(singular values grow ~4x per step; it overflows in ~4 steps on GPU). The
Muon paper (Jordan et al., Eq. 4: G <- G(3.4445 I - 4.7750 A + 2.0315 A^2),
A = G^T G) and the official reference implementation both give the bounded
iteration above, which we implement.

Notes:
- The global gradient norm is computed once across BOTH groups (all params),
  matching the paper's global ||g||_2.
- The momentum form here (m = beta*m + g; u = beta*m + g) is the paper's
  Algorithm 8; the original Muon repo instead uses m = beta*m + (1-beta)*g.
  The paper's tuned lr (eta=0.016) corresponds to the paper's form.
- The NS polynomial flattens the spectrum of u (all singular values driven
  toward a common scale) rather than producing a strict orthogonal matrix;
  the paper's eta is tuned for that output scale.
"""

from __future__ import annotations

import math

import torch
from torch.optim import Optimizer

from .common import clip_scale, global_grad_norm


def newton_schulz(G: torch.Tensor, steps: int = 5, eps: float = 1e-5) -> torch.Tensor:
    """Newton-Schulz orthogonalization (see module docstring for the exact
    iteration and the typo in Wen et al.'s Algorithm 8)."""
    X = G / (G.norm() + eps)
    transpose = X.size(0) > X.size(1)
    if transpose:
        X = X.t().contiguous()
    for _ in range(steps):
        A = X @ X.t()
        B = -4.7750 * A + 2.0315 * (A @ A)
        X = 3.4445 * X + B @ X
    if transpose:
        X = X.t().contiguous()
    return X


class Muon(Optimizer):
    """Two-group optimizer: muon update for hidden 2-D matrices, AdamW for
    everything else (embedding, head, norms). Build the groups in the
    training script (see src/part2/train.py::build_optimizer)."""

    def __init__(
        self,
        param_groups,
        # muon path
        lr: float = 0.016,
        beta: float = 0.95,
        eps: float = 1e-5,
        ns_steps: int = 5,
        weight_decay: float = 0.1,
        gnorm: float = 1.0,
        # adam path
        lr_adam: float = 0.0032,
        betas: tuple[float, float] = (0.8, 0.98),
        eps_adam: float = 1e-15,
        weight_decay_adam: float = 0.1,
    ):
        # Normalize each group to carry both rule sets explicitly.
        groups = []
        for g in param_groups:
            g = dict(g)
            g.setdefault("lr", lr if g.get("use_muon", True) else lr_adam)
            g.setdefault("use_muon", True)
            groups.append(g)
        defaults = dict(
            lr=lr, beta=beta, eps=eps, ns_steps=ns_steps,
            weight_decay=weight_decay, gnorm=gnorm,
            lr_adam=lr_adam, betas=betas, eps_adam=eps_adam,
            weight_decay_adam=weight_decay_adam,
            use_muon=True,
        )
        super().__init__(groups, defaults)

    def _adamw_step(self, group, p, g, s):
        lr = group["lr"]
        b1, b2 = group["betas"]
        eps = group["eps_adam"]
        wd = group["weight_decay_adam"]
        state = self.state[p]
        if len(state) == 0:
            state["step"] = 0
            state["m"] = torch.zeros_like(p)
            state["v"] = torch.zeros_like(p)
        state["step"] += 1
        t = state["step"]
        m, v = state["m"], state["v"]
        m.mul_(b1).add_(g, alpha=1.0 - b1)
        v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
        m_hat = m / (1.0 - b1**t)
        v_hat = v / (1.0 - b2**t)
        p.data.addcdiv_(m_hat, v_hat.sqrt() + eps, value=-lr)
        if wd != 0:
            p.data.mul_(1.0 - lr * wd)

    def _muon_step(self, group, p, g, s):
        lr = group["lr"]
        beta = group["beta"]
        eps = group["eps"]
        steps = group["ns_steps"]
        wd = group["weight_decay"]
        state = self.state[p]
        if len(state) == 0:
            state["m"] = torch.zeros_like(p)
        m = state["m"]
        m.mul_(beta).add_(g, alpha=1.0)      # m_t = beta m_{t-1} + g_hat (paper form)
        u = m.mul(beta).add_(g, alpha=1.0)   # u = beta m_t + g_hat
        u = newton_schulz(u, steps=steps, eps=eps)
        scale = max(1.0, math.sqrt(p.size(0) / p.size(1)))
        p.data.add_(u * scale, alpha=-lr)
        if wd != 0:
            p.data.mul_(1.0 - lr * wd)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        gnorm = global_grad_norm(self.param_groups)  # global across both groups
        for group in self.param_groups:
            s = clip_scale(gnorm, group["gnorm"])
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.detach() * s
                if group["use_muon"]:
                    if p.dim() != 2:
                        raise ValueError("muon group may only contain 2-D parameters")
                    self._muon_step(group, p, g, s)
                else:
                    self._adamw_step(group, p, g, s)
        return loss
