"""Mixture-of-Experts FFN module (part 1).

Design (all five variants live in this one class, parameterized by config):

- Experts are indexed 0..E-1: routed experts first (indices 0..E-n_shared-1),
  shared experts last (indices E-n_shared..E-1). This ordering is what the
  language-specialization heatmap (part1/plot.py) uses.
- Router: a bias-free linear map over the *routed* experts only; tokens pick
  `top_k` of them. Gating: softmax over the top-k logits, which is exactly the
  GShard-style "softmax then renormalize the top-k weights" (softmax is
  shift-invariant, so the two formulations are identical).
- Dispatch/combine: vectorized scatter/gather. Tokens are sorted by their
  assigned expert so each expert runs one contiguous batched matmul, then
  weighted outputs are scattered back (a token may contribute to several
  experts when top_k > 1). Shared experts run on every token.
- Load balancing: Switch-style auxiliary loss
      L_balance = n_routed * sum_i f_i * P_i
  where f_i = fraction of (token, slot) pairs sent to routed expert i and
  P_i = mean router probability for expert i. One value per layer; the
  training loop averages them across layers and scales by the config
  coefficient (see part1/train.py).
- Usage tracking: when `track_usage` is enabled (done by eval code), every
  forward accumulates per-expert token counts into `usage_counts`
  (routed experts count tokens routed to them; shared experts count all
  tokens). A token routed to two experts under top-2 is counted in both.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import TransformerConfig
from .mlp import MLP, MLPConfig


class MoE(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.cfg = cfg
        self.n_experts = cfg.n_experts
        self.n_shared = cfg.n_shared_experts
        self.n_routed = cfg.n_experts - self.n_shared
        self.top_k = cfg.top_k
        self.expert_expansion = cfg.expert_expansion

        # Router over the routed experts only.
        self.router = nn.Linear(cfg.D_model, self.n_routed, bias=False)

        # All experts (routed first, shared last) share the same MLP shape.
        hidden = cfg.expert_expansion * cfg.D_model
        spec = MLPConfig(D_model=cfg.D_model, hidden_dim=hidden, use_bias=False)
        self.experts = nn.ModuleList([MLP(spec) for _ in range(self.n_experts)])

        # Diagnostics / tracking (not parameters).
        self.last_balance_loss: torch.Tensor | None = None
        self.last_router_probs: torch.Tensor | None = None
        self.last_selected: torch.Tensor | None = None
        self.track_usage: bool = False
        self.usage_counts: torch.Tensor | None = None
        self.token_mask: torch.Tensor | None = None

    # -- usage tracking -------------------------------------------------------

    def reset_usage(self):
        self.usage_counts = torch.zeros(self.n_experts, dtype=torch.long)
        self.track_usage = True

    def set_token_mask(self, mask: torch.Tensor | None):
        """mask: (B, N) bool, True = real token. Set before each forward so
        padding is excluded from BOTH the load-balance statistics and the usage
        histogram; None treats every position as real. Sequences here are padded
        to N_ctx and are much shorter than it, so leaving this unset lets padding
        dominate both."""
        self.token_mask = mask

    def get_usage(self) -> torch.Tensor:
        if self.usage_counts is None:
            raise RuntimeError("call reset_usage() before get_usage()")
        return self.usage_counts

    def stop_usage(self):
        self.track_usage = False

    # -- forward --------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, N, D) -> (B, N, D)."""
        B, N, D = x.shape
        x_flat = x.reshape(B * N, D)
        M = x_flat.size(0)

        # 1) Router: probabilities and top-k selection over routed experts.
        logits = self.router(x_flat)  # (M, n_routed)
        probs = F.softmax(logits, dim=-1)  # full softmax over routed experts
        _, topi = torch.topk(logits, self.top_k, dim=-1)  # (M, k)
        # Gate = the FULL-softmax probability of each chosen expert (Switch,
        # Fedus et al. 2021 Eq. 1), NOT a softmax renormalized over the top-k.
        # The renormalized form collapses to the constant 1.0 when top_k == 1,
        # which zeroes d(weights)/d(logits) and leaves the router of variants 2
        # and 4 untrained by the combine path. Gates are deliberately left
        # un-renormalized so all four MoE variants use one identical rule.
        weights = probs.gather(-1, topi)  # (M, k)

        # 2) Load-balance auxiliary loss (Switch style), stored per layer.
        #    f (the hard assignment histogram) is non-differentiable and stays
        #    under no_grad, but P must keep its graph: the gradient of this loss
        #    w.r.t. the router flows entirely through P. Detaching the whole
        #    expression made `balance_coef * bal` a constant in the training loss.
        valid = None if self.token_mask is None else self.token_mask.reshape(-1).bool()
        n_valid = M if valid is None else int(valid.sum())
        with torch.no_grad():
            sel = topi if valid is None else topi[valid]
            f = torch.bincount(sel.reshape(-1), minlength=self.n_routed).float() / max(
                n_valid * self.top_k, 1
            )
        P = (probs if valid is None else probs[valid]).mean(dim=0)
        self.last_balance_loss = self.n_routed * (f * P).sum()
        self.last_router_probs = probs
        self.last_selected = topi

        # 3) Dispatch routed tokens: sort (token, slot) pairs by expert.
        flat_expert = topi.reshape(-1)  # (M*k,)
        sorted_expert, sort_perm = torch.sort(flat_expert)
        token_idx = torch.arange(M, device=x.device).repeat_interleave(self.top_k)[sort_perm]
        x_sorted = x_flat.index_select(0, token_idx)  # (M*k, D)

        counts = torch.bincount(flat_expert, minlength=self.n_routed)
        x_by_expert = torch.split(x_sorted, counts.tolist(), dim=0)
        w_flat = weights.reshape(-1)[sort_perm]  # per (token, slot) weight

        out_flat = x_flat.new_zeros(M, D)
        slot = 0
        for e in range(self.n_routed):
            if counts[e] > 0:
                ye = self.experts[e](x_by_expert[e])  # (n_e, D)
                w = w_flat[slot : slot + int(counts[e])]
                out_flat.index_add_(0, token_idx[slot : slot + int(counts[e])], ye * w.unsqueeze(-1))
                slot += int(counts[e])

        # 4) Shared experts: apply to every token, weight 1 each.
        for e in range(self.n_routed, self.n_experts):
            out_flat = out_flat + self.experts[e](x_flat)

        # 5) Usage accounting (evaluation only; cheap bincount).
        if self.track_usage and self.usage_counts is not None:
            with torch.no_grad():
                if self.usage_counts.device != x.device:
                    self.usage_counts = self.usage_counts.to(x.device)
                add = torch.zeros(self.n_experts, dtype=torch.long, device=x.device)
                if self.n_routed:
                    add[: self.n_routed] = torch.bincount(
                        (topi if valid is None else topi[valid]).reshape(-1),
                        minlength=self.n_routed,
                    )
                if self.n_shared:
                    # Shared experts run on every real token, once each.
                    add[self.n_routed :] = n_valid
                self.usage_counts += add

        return out_flat.view(B, N, D)


def set_token_mask(model: nn.Module, mask: torch.Tensor | None) -> None:
    """Broadcast a (B, N) validity mask to every MoE layer in `model`.

    No-op on the dense baseline. Call it before each forward whose batch
    contains padding, and clear it (mask=None) afterwards.
    """
    for m in model.modules():
        if isinstance(m, MoE):
            m.set_token_mask(mask)
