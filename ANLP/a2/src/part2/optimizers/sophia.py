"""Sophia-H -- Hessian-diagonal second-order optimizer.

Implements Wen et al. (2025) Algorithm 4 ("Sophia-H"), a simplified Sophia
(Liu et al. 2024) in which the second-order state is an estimate of the
Hessian *diagonal* (obtained with randomized Hessian-vector products) and
the update divides the momentum by that diagonal:

    g_t  = grad L(theta_t)
    m_t  = b1 m_{t-1} + (1-b1) g_t
    if t mod k == 1:
        r ~ {+/-1}^d                       (Rademacher, re-sampled each HVP)
        u  = grad_theta (r . grad L(theta)) = H r       (double backward)
        h_hat = r (.) u                        -> unbiased estimate of diag(H)
        h_t  = b2 h_{t-k} + (1-b2) h_hat
    else:
        h_t = h_{t-1}
    theta <- theta - eta_t * lambda * theta
    theta <- theta - eta_t * clip( m_t / max(gamma h_t, eps), 1 )

Interpretation notes:
- u = H r is computed with one forward + two backward passes: grads are
  computed with create_graph=True; S = sum_p (r_p * g_p).sum() is a graph
  scalar equal to the directional derivative D_r L; a second backward of S
  yields grad S = H r (exact in exact arithmetic).
- E_r[r (.) (H r)] = diag(H), so h_t tracks the Hessian diagonal; dividing
  the momentum by gamma*h is a diagonal-Newton step. clip(., 1) is applied
  as an elementwise clamp to [-1, 1], bounding the per-coordinate step.
- h is only updated on HVP steps, so the EMA there is exactly the paper's
  h_t = b2 h_{t-k} + (1-b2) h_hat.
- Unlike the other benchmarked optimizers, Algorithm 4 lists no gnorm, so no
  gradient clipping is applied here.
- Sophia needs the model and the current batch: the training loop calls
  set_batch(input_ids, labels) before step(). step() performs the forward
  pass itself and also sets p.grad = g_t for logging.
"""

from __future__ import annotations

import torch
from torch.optim import Optimizer


class Sophia(Optimizer):
    def __init__(
        self,
        params,
        model,
        lr: float = 0.004,
        betas: tuple[float, float] = (0.95, 0.9),  # (b1 momentum, b2 hessian-EMA)
        gamma: float = 0.0125,
        eps: float = 1e-7,
        weight_decay: float = 0.0,
        hvp_every: int = 1,  # k in the paper
    ):
        defaults = dict(
            lr=lr, betas=betas, gamma=gamma, eps=eps,
            weight_decay=weight_decay, hvp_every=hvp_every,
        )
        super().__init__(params, defaults)
        self.model = model
        # Identity-based map param -> its param group (avoids `p in group`,
        # which does elementwise tensor equality).
        self._group_of = {}
        for group in self.param_groups:
            for p in group["params"]:
                self._group_of[id(p)] = group
        self._batch = None
        self.t = 0  # global step counter (Algorithm 4 indexes by t)

    def set_batch(self, input_ids: torch.Tensor, labels: torch.Tensor):
        """Provide the batch this step's gradient/HVP is computed on."""
        self._batch = (input_ids, labels)

    def step(self, closure=None):
        if self._batch is None:
            raise RuntimeError("Sophia.step() requires set_batch(input_ids, labels) first")
        inp, labels = self._batch
        self.t += 1
        t = self.t

        # Forward + first-order gradients WITH the second-order graph kept.
        loss = self.model(inp, labels)[0]
        grads = torch.autograd.grad(loss, self.model.parameters(),
                                    retain_graph=True, create_graph=True)

        # Randomized Hessian-diagonal estimate, every k-th step.
        hvp_every = max(1, self.param_groups[0]["hvp_every"])
        r_list = None
        hvp = None
        # Algorithm 4 refreshes h on t = 1, 1+k, 1+2k, ...  Written as
        # `t % k == 1` this silently never fires for k == 1 (t % 1 is always 0).
        if (t - 1) % hvp_every == 0:
            r_list = [torch.randint(0, 2, g.shape, dtype=g.dtype, device=g.device) * 2 - 1
                      for g in grads]
            S = sum(torch.sum(r * g) for r, g in zip(r_list, grads))  # scalar = D_r L
            hvp = torch.autograd.grad(S, self.model.parameters(), retain_graph=False)

        # Apply updates.
        for idx, p in enumerate(self.model.parameters()):
            group = self._group_of[id(p)]
            lr = group["lr"]
            b1, b2 = group["betas"]
            gamma = group["gamma"]
            eps = group["eps"]
            wd = group["weight_decay"]
            g = grads[idx]
            if p.grad is None and g is None:
                continue
            # g was built with create_graph=True; storing it un-detached would
            # pin the whole double-backward graph on the parameter until the
            # next step overwrites it.
            p.grad = g.detach()
            state = self.state[p]
            if len(state) == 0:
                state["m"] = torch.zeros_like(p)
                state["h"] = torch.zeros_like(p)
            m, h = state["m"], state["h"]
            m.mul_(b1).add_(p.grad, alpha=1.0 - b1)
            if hvp is not None:
                h_hat = hvp[idx] * r_list[idx]  # unbiased diag(H) estimate
                h.mul_(b2).add_(h_hat, alpha=1.0 - b2)
            if wd != 0:
                p.data.mul_(1.0 - lr * wd)
            ratio = m / torch.clamp_min(gamma * h, eps)
            p.data.add_(torch.clamp(ratio, -1.0, 1.0), alpha=-lr)
        self._batch = None
        return loss
