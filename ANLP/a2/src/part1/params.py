"""Parameter accounting for part 1 (total vs active params, budget checks).

Definitions:
  total  = every parameter in the model (routers, all experts, attention,
           norms, embedding, head).
  active = parameters read/written on a forward pass. Everything is active
           except the experts that are *routed* but not selected: per MoE
           layer, (n_experts - (n_shared + top_k)) experts are inactive.
           (Routers, shared experts, and everything outside the MoE blocks
           is always active.)

Budget rules checked by verify_param_counts():
  variants 2-4: total FFN capacity == dense FFN capacity (8*D^2 per layer),
                i.e. n_experts * 2*expansion*D^2 == 2*dense_expansion*D^2.
  variant 5:    active FFN capacity == dense FFN capacity,
                (n_shared + top_k) * 2*expansion*D^2 == 2*dense_expansion*D^2.
  all MoE variants: total == dense_total + n_layers * router_params (the only
  permitted excess over the dense model is the router; it is accounted for
  exactly rather than absorbed into the comparison).
"""

from __future__ import annotations

import torch

from .config import EXPECTED_MOE_SPECS, TransformerConfig
from .moe import MoE


def count_total_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def count_active_params(model: torch.nn.Module, cfg: TransformerConfig) -> int:
    """Structural count: subtract the parameters of the unselected routed
    experts from the total. Assumes uniform expert shapes (true by
    construction) and that the only inactive parameters are those experts."""
    if cfg.ffn_variant == "dense":
        return count_total_params(model)
    n_active_experts = cfg.n_shared_experts + cfg.top_k
    moe_layers = [m for m in model.modules() if isinstance(m, MoE)]
    if not moe_layers:
        return count_total_params(model)
    expert_params = sum(p.numel() for p in moe_layers[0].experts[0].parameters())
    inactive_per_layer = (cfg.n_experts - n_active_experts) * expert_params
    total = count_total_params(model)
    return total - cfg.n_layers * inactive_per_layer


def router_params_per_layer(cfg: TransformerConfig) -> int:
    return (cfg.n_experts - cfg.n_shared_experts) * cfg.D_model


def ffn_params_per_layer(cfg: TransformerConfig) -> int:
    """Total (all-expert) FFN params of one MoE/dense layer, excl. router."""
    if cfg.ffn_variant == "dense":
        return 2 * cfg.dense_expansion * cfg.D_model ** 2
    return cfg.n_experts * 2 * cfg.expert_expansion * cfg.D_model ** 2


def active_ffn_params_per_layer(cfg: TransformerConfig) -> int:
    if cfg.ffn_variant == "dense":
        return ffn_params_per_layer(cfg)
    n_active = cfg.n_shared_experts + cfg.top_k
    return n_active * 2 * cfg.expert_expansion * cfg.D_model ** 2


def dense_ffn_params_per_layer(cfg: TransformerConfig) -> int:
    return 2 * cfg.dense_expansion * cfg.D_model ** 2


def verify_param_counts(model: torch.nn.Module, cfg: TransformerConfig) -> dict:
    """Check the assignment's parameter budgets. Returns a dict of counts for
    logging; raises AssertionError on any mismatch."""
    total = count_total_params(model)
    active = count_active_params(model, cfg)
    out = {
        "total_params": total,
        "active_params": active,
        "total_M": total / 1e6,
        "active_M": active / 1e6,
    }
    if cfg.ffn_variant == "dense":
        assert active == total
        return out

    # 1) MoE knobs must match the per-variant spec (guards against YAML typos).
    expected = EXPECTED_MOE_SPECS[cfg.ffn_variant]
    actual = (cfg.n_experts, cfg.n_shared_experts, cfg.top_k, cfg.expert_expansion)
    assert actual == expected, f"MoE spec {actual} != expected {expected} for {cfg.ffn_variant}"

    # 2) FFN budget, exact integer check.
    dense_ffn = dense_ffn_params_per_layer(cfg)
    moe_layers = [m for m in model.modules() if isinstance(m, MoE)]
    n_moe = len(moe_layers)
    expert_params = sum(p.numel() for p in moe_layers[0].experts[0].parameters())
    router_params = sum(p.numel() for p in moe_layers[0].router.parameters())
    ffn_total = n_moe * cfg.n_experts * expert_params
    router_total = n_moe * router_params
    base = total - ffn_total - router_total
    dense_total = base + n_moe * dense_ffn

    if cfg.ffn_variant == "moe_top2_wide":
        # Variant 5: ACTIVE params == dense baseline (up to the router
        # overhead, which is active in the MoE model and absent in dense).
        assert active_ffn_params_per_layer(cfg) == dense_ffn, (
            f"variant 5 active FFN {active_ffn_params_per_layer(cfg)} != dense {dense_ffn}"
        )
        assert active == dense_total + router_total, (
            f"variant 5 active {active} != dense_total {dense_total} + router {router_total}"
        )
    else:
        # Variants 2-4: TOTAL params == dense baseline (up to router).
        assert ffn_params_per_layer(cfg) == dense_ffn, (
            f"{cfg.ffn_variant} total FFN {ffn_params_per_layer(cfg)} != dense {dense_ffn}"
        )
        assert total == dense_total + router_total, (
            f"total {total} != dense_total {dense_total} + router {router_total}"
        )
    out["dense_total_params"] = dense_total
    out["router_params"] = router_total
    out["base_params"] = base
    return out
