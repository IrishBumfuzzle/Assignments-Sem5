"""Model configuration for part 1 (MoE translation model).

Field names follow the assignment's appendix (D_model, N_ctx, ...). YAML configs
use the short names (d_model, n_ctx); `from_dict` normalizes both.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, asdict
from typing import Any


@dataclass
class TransformerConfig:
    D_model: int = 512
    N_ctx: int = 512
    n_heads: int = 8
    n_layers: int = 6
    vocab_size: int = 32768
    pad_token_id: int = 0
    tie_weights: bool = True
    ffn_variant: str = "dense"
    # MoE options (used when ffn_variant != "dense")
    n_experts: int = 4
    n_shared_experts: int = 0
    top_k: int = 1
    expert_expansion: int = 1
    dense_expansion: int = 4  # dense FFN: D -> dense_expansion*D -> D
    norm_eps: float = 1e-6

    def ffn_hidden(self) -> int:
        """Hidden width of the *dense* FFN used for budget comparisons."""
        return self.dense_expansion * self.D_model

    @staticmethod
    def _rename(key: str) -> str:
        return {
            "d_model": "D_model",
            "n_ctx": "N_ctx",
            "n_routed_experts": "n_routed_experts",
        }.get(key, key)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TransformerConfig":
        known = {f.name for f in fields(cls)}
        # n_routed_experts is not stored (it is n_experts - n_shared_experts)
        kw = {}
        for k, v in d.items():
            name = cls._rename(k)
            if name in known:
                kw[name] = v
        return cls(**kw)

    def to_dict(self) -> dict:
        return asdict(self)


# The FFN budget the assignment fixes for variants 2-4 (total params == dense)
# and for variant 5 (active params == dense): with D_model = D and bias-free
# two-layer experts, one expert of expansion `e` costs 2*e*D^2 params.
#
#   dense:                total/active per layer = 2 * dense_expansion * D^2
#   moe_top1:             4 experts, e=1 -> total 8 D^2, active 2 D^2
#   moe_top2:             4 experts, e=1 -> total 8 D^2, active 4 D^2
#   moe_shared1_routed1:  4 experts (1 shared), e=1 -> total 8 D^2, active 4 D^2
#   moe_top2_wide:        4 experts, e=2 -> total 16 D^2, active 8 D^2
EXPECTED_MOE_SPECS: dict[str, tuple[int, int, int, int]] = {
    # variant: (n_experts, n_shared_experts, top_k, expert_expansion)
    "moe_top1": (4, 0, 1, 1),
    "moe_top2": (4, 0, 2, 1),
    "moe_shared1_routed1": (4, 1, 1, 1),
    "moe_top2_wide": (4, 0, 2, 2),
}


def apply_ffn_spec(cfg: TransformerConfig) -> TransformerConfig:
    """Fill the per-variant MoE knobs from EXPECTED_MOE_SPECS.

    The assignment fixes the expert topology/budget per variant, so this
    table is the single source of truth: any n_experts/n_shared_experts/
    top_k/expert_expansion values set elsewhere (e.g. in the YAML) are
    overwritten for MoE variants. Dense is untouched.
    """
    if cfg.ffn_variant != "dense" and cfg.ffn_variant in EXPECTED_MOE_SPECS:
        n_experts, n_shared, top_k, expansion = EXPECTED_MOE_SPECS[cfg.ffn_variant]
        cfg.n_experts = n_experts
        cfg.n_shared_experts = n_shared
        cfg.top_k = top_k
        cfg.expert_expansion = expansion
    return cfg


def validate_ffn_spec(cfg: TransformerConfig) -> None:
    """Raise if the MoE knobs do not match the assignment's per-variant budget."""
    if cfg.ffn_variant == "dense":
        return
    expected = EXPECTED_MOE_SPECS.get(cfg.ffn_variant)
    if expected is None:
        raise ValueError(f"unknown ffn_variant: {cfg.ffn_variant!r}")
    actual = (cfg.n_experts, cfg.n_shared_experts, cfg.top_k, cfg.expert_expansion)
    if actual != expected:
        raise ValueError(
            f"ffn_variant={cfg.ffn_variant!r} requires "
            f"(n_experts, n_shared, top_k, expert_expansion)={expected}, got {actual}"
        )
    if cfg.n_shared_experts + cfg.top_k > cfg.n_experts:
        raise ValueError("top_k + n_shared_experts must not exceed n_experts")
