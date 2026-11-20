"""The FFN building block shared by the dense baseline (variant 1) and all
MoE experts (variants 2-5).

Bias-free two-layer MLP with GELU, in the LLaMA/GPT-NeoX convention:
D -> hidden -> D. Keeping every variant bias-free is what makes the
assignment's parameter budgets hold *exactly*:

  dense (hidden = 4D):      2 * 4D * D  = 8 D^2  per layer
  variant 2 (4 experts, e=1, top-1):   total 4 * 2 D^2 = 8 D^2
  variant 3 (4 experts, e=1, top-2):   total 8 D^2
  variant 4 (1 shared + 3 routed, e=1, top-1): total 8 D^2
  variant 5 (4 experts, e=2, top-2):   active 2 * 2 * 2D^2 = 8 D^2
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class MLPConfig:
    D_model: int
    hidden_dim: int
    use_bias: bool = False
    activation: str = "gelu"


class MLP(nn.Module):
    def __init__(self, config: MLPConfig):
        super().__init__()
        assert config.activation in ("gelu", "relu")
        self.fc1 = nn.Linear(config.D_model, config.hidden_dim, bias=config.use_bias)
        self.act = nn.GELU() if config.activation == "gelu" else nn.ReLU()
        self.fc2 = nn.Linear(config.hidden_dim, config.D_model, bias=config.use_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, N_ctx, D_model) -> (B, N_ctx, D_model)
        return self.fc2(self.act(self.fc1(x)))
