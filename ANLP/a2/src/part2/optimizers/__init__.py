"""Optimizer registry for part 2.

`build_optimizer` maps a config entry to a `torch.optim.Optimizer` subclass
instance. Only `torch.optim.Optimizer` is imported from torch.optim anywhere
in this package (per the assignment constraint).

Per-optimizer hyperparameters default to the (approximately best) 130M / 1x
Chinchilla settings from Wen et al. (2025), Appendix C, Table 36/47/59/82/94:
  AdamW:  b1=0.90 b2=0.98 eps=1e-20 eta=0.008 gnorm=1 lam=0.1
  NadamW: b1=0.95 b2=0.98 eps=1e-25 eta=0.008 gnorm=1 lam=0.1
  Lion:   b1=0.90 b2=0.95        eta=0.002 gnorm=1 lam=0.7
  Muon:   beta=0.95 eps_ns=1e-5 eta=0.016 | AdamW part: eta=0.0032 b1=0.8
          b2=0.98 eps=1e-15 lam=0.1
  Sophia: b1=0.95 b2=0.90 eps=1e-7 gamma=0.0125 eta=0.004 lam=0
(The benchmark paper's per-optimizer LR schedules are step-based; part 2 uses
the assignment's linear schedule, so warmup is applied as a fraction of total
steps in the training loop.)
"""

from __future__ import annotations

from .adamw import AdamW
from .lion import Lion
from .muon import Muon
from .nadamw import NadamW
from .sophia import Sophia

OPTIMIZERS = {
    "adamw": AdamW,
    "nadamw": NadamW,
    "lion": Lion,
    "muon": Muon,
    "sophia": Sophia,
}

DEFAULTS = {
    "adamw": dict(lr=0.008, betas=(0.9, 0.98), eps=1e-20, weight_decay=0.1, gnorm=1.0),
    "nadamw": dict(lr=0.008, betas=(0.95, 0.98), eps=1e-25, weight_decay=0.1, gnorm=1.0),
    "lion": dict(lr=0.002, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.7, gnorm=1.0),
    "muon": dict(
        lr=0.016, beta=0.95, eps=1e-5, ns_steps=5, weight_decay=0.1, gnorm=1.0,
        lr_adam=0.0032, betas=(0.8, 0.98), eps_adam=1e-15, weight_decay_adam=0.1,
    ),
    "sophia": dict(
        lr=0.004, betas=(0.95, 0.9), gamma=0.0125, eps=1e-7,
        weight_decay=0.0, hvp_every=1,
    ),
}


def split_muon_params(model) -> tuple[list, list]:
    """Return (matrix_params, other_params) for Muon.

    matrix: 2-D params of the transformer layers (attention projections,
    dense/MoE FFN weights). other: embedding + LM head (tied to one tensor in
    this codebase) + all 1-D params (RMSNorm weights, biases).
    """
    exclude = {model.tok.weight}  # tied embedding/head
    mat, other = [], []
    for p in model.parameters():
        if p.dim() == 2 and p not in exclude:
            mat.append(p)
        else:
            other.append(p)
    return mat, other


def build_optimizer(name: str, model, params_cfg: dict):
    """Instantiate optimizer `name` for `model` with config `params_cfg`."""
    name = name.lower()
    if name not in OPTIMIZERS:
        raise ValueError(f"unknown optimizer {name!r}; choose from {sorted(OPTIMIZERS)}")
    cfg = {**DEFAULTS[name], **params_cfg}

    if name == "muon":
        mat, other = split_muon_params(model)
        if not mat:
            raise ValueError("muon found no 2-D matrix parameters")
        groups = [
            dict(params=mat, use_muon=True, lr=cfg.pop("lr")),
            dict(params=other, use_muon=False, lr=cfg.pop("lr_adam")),
        ]
        return Muon(groups, **cfg)
    if name == "sophia":
        return Sophia(list(model.parameters()), model, **cfg)
    return OPTIMIZERS[name](model.parameters(), **cfg)


__all__ = ["OPTIMIZERS", "DEFAULTS", "build_optimizer", "split_muon_params",
           "AdamW", "NadamW", "Lion", "Muon", "Sophia"]
