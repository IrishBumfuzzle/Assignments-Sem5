"""Decoder-only transformer LM (part 1).

- RMSNorm (LLaMA-style pre-norm: h = h + ffn(rms(h)))
- Multi-head causal self-attention, implemented with explicit masks and plain
  matmuls (fully autograd-differentiable, including double backward, and it
  carries a KV cache for autoregressive generation).
- FFN: dense MLP or MoE (see moe.py) depending on config.ffn_variant.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import TransformerConfig, validate_ffn_spec
from .moe import MoE
from .mlp import MLP, MLPConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute the RMS in float32 for numerical stability.
        norm = (x.float().pow(2).mean(-1, keepdim=True) + self.eps).rsqrt()
        return (x * norm.to(x.dtype)) * self.weight


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Split-half rotation, the GPT-NeoX / Pythia convention: the pair partner
    of x_i is x_{i + Dh/2}, not the adjacent x_{i+1}."""
    d = x.shape[-1] // 2
    return torch.cat([-x[..., d:], x[..., :d]], dim=-1)


class RotaryEmbedding(nn.Module):
    """Rotary position embeddings (Su et al. 2021).

    Rotates q and k by an angle proportional to their absolute position, in
    Dh/2 independent 2-D planes with geometrically spaced frequencies. Because
    the rotation is orthogonal, the score q_m . k_n collapses to a function of
    (m - n) alone, so the model sees relative position and left-padded batches
    stay correct as long as the real tokens are contiguous.

    cos/sin are cached to max_seq_len and kept in fp32 (the angles must not be
    rounded at bf16 for large positions); they are cast to the activation dtype
    at use. Buffers are non-persistent so they stay out of the checkpoint.
    """

    def __init__(self, head_dim: int, max_seq_len: int, base: float = 10000.0):
        super().__init__()
        assert head_dim % 2 == 0, "RoPE needs an even head_dim"
        self.head_dim = head_dim
        self.base = base
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len, torch.device("cpu"))

    def _build_cache(self, seq_len: int, device: torch.device):
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device))      # (seq_len, Dh/2)
        emb = torch.cat([freqs, freqs], dim=-1)               # (seq_len, Dh)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)
        self._cached_len = seq_len

    def forward(self, q: torch.Tensor, k: torch.Tensor, offset: int = 0):
        """q, k: (B, H, L, Dh), both occupying absolute positions
        offset .. offset+L-1. Under a KV cache the cached keys were already
        rotated when they were new, so only the incoming k is rotated here."""
        L = q.size(-2)
        if offset + L > self._cached_len or self.cos_cached.device != q.device:
            self._build_cache(max(offset + L, self._cached_len), q.device)
        cos = self.cos_cached[offset : offset + L].to(q.dtype)   # (L, Dh)
        sin = self.sin_cached[offset : offset + L].to(q.dtype)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        return q, k


class CausalSelfAttention(nn.Module):
    """Standard MHA with KV-cache support.

    Returns (out, new_k, new_v). When `past` is given, only the new queries
    are attended over (past_k, new_k) -- this is the fast path used during
    autoregressive generation.
    """

    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        assert cfg.D_model % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.D_model // cfg.n_heads

        # Single fused projection for Q, K, V (bias-free, as in the appendix).
        self.c_attn = nn.Linear(cfg.D_model, 3 * cfg.D_model, bias=False)
        self.c_proj = nn.Linear(cfg.D_model, cfg.D_model, bias=False)
        self.rope = RotaryEmbedding(self.head_dim, cfg.N_ctx)

    def forward(
        self,
        x: torch.Tensor,
        past: tuple[torch.Tensor, torch.Tensor] | None = None,
        key_mask: torch.Tensor | None = None,
    ):
        """key_mask: (B, seq_len) bool over the FULL key sequence (past +
        current), True = real token. None means every key is real."""
        B, L, D = x.shape
        qkv = self.c_attn(x).view(B, L, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)  # each (B, H, L, Dh)

        # Rotate BEFORE appending to the cache: q and the incoming k share the
        # absolute positions start .. start+L-1, while the cached keys were
        # already rotated at their own positions when they were new.
        start = past[0].size(2) if past is not None else 0
        q, k = self.rope(q, k, offset=start)

        if past is not None:
            k = torch.cat([past[0], k], dim=2)
            v = torch.cat([past[1], v], dim=2)
        seq_len = k.size(2)
        assert start == seq_len - L

        # Causal mask: query at absolute position `start + i` sees keys <= that.
        q_pos = torch.arange(start, start + L, device=x.device).unsqueeze(1)
        k_pos = torch.arange(seq_len, device=x.device).unsqueeze(0)
        causal = k_pos <= q_pos  # (L, seq_len), True = allowed
        allowed = causal[None, None].expand(B, 1, L, seq_len)

        if key_mask is not None:
            # Drop padding keys. Right-padded batches are unaffected (causal
            # already hides them); left-padded generation batches are not.
            assert key_mask.shape == (B, seq_len), (
                f"key_mask {tuple(key_mask.shape)} must cover the full key "
                f"sequence {(B, seq_len)}"
            )
            allowed = allowed & key_mask.bool()[:, None, None, :]
            # A padding QUERY has no legal key left, and an all -inf softmax row
            # is NaN -- which then poisons real positions through 0 * NaN in
            # attn @ v at the next layer. Let every query keep its own position;
            # a no-op for real tokens (causal already allows the diagonal).
            allowed = allowed | (k_pos == q_pos)[None, None]

        attn = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        attn = attn.masked_fill(~allowed, float("-inf"))
        attn = F.softmax(attn, dim=-1)
        y = torch.matmul(attn, v)  # (B, H, L, Dh)
        y = y.transpose(1, 2).reshape(B, L, D)
        return self.c_proj(y), (k, v)


class TransformerBlock(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.D_model, cfg.norm_eps)
        self.attn = CausalSelfAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.D_model, cfg.norm_eps)
        if cfg.ffn_variant == "dense":
            hidden = cfg.dense_expansion * cfg.D_model
            self.ffn = MLP(MLPConfig(D_model=cfg.D_model, hidden_dim=hidden, use_bias=False))
        else:
            validate_ffn_spec(cfg)
            self.ffn = MoE(cfg)

    def forward(self, x: torch.Tensor, past=None, key_mask=None):
        a, new_past = self.attn(self.attn_norm(x), past, key_mask)
        x = x + a
        x = x + self.ffn(self.ffn_norm(x))
        return x, new_past


class TransformerLM(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        validate_ffn_spec(cfg)
        self.config = cfg
        self.tok = nn.Embedding(cfg.vocab_size, cfg.D_model)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm_f = RMSNorm(cfg.D_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.D_model, cfg.vocab_size, bias=False)
        if cfg.tie_weights:
            self.lm_head.weight = self.tok.weight

        # GPT-2 initialisation. Without this the layers keep PyTorch's
        # defaults, and nn.Embedding's default is N(0, 1) -- ~40x larger than
        # the Linear layers. With tied weights that scale lands straight on
        # the logits: measured logit std 22.8 and an initial loss of 456
        # nats/token instead of ln(vocab) = 10.4.
        self.apply(self._init_weights)
        # Residual output projections are scaled by 1/sqrt(2 * n_layers) so the
        # variance of the residual stream stays O(1) with depth; each layer
        # writes to it twice (attention and FFN). The suffixes cover the dense
        # FFN and every MoE expert alike (blocks.N.ffn.experts.K.fc2.weight).
        for name, param in self.named_parameters():
            if name.endswith("c_proj.weight") or name.endswith("fc2.weight"):
                nn.init.normal_(param, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))

    @staticmethod
    def _init_weights(module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        past: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
        attention_mask: torch.Tensor | None = None,
    ):
        """Returns (loss|None, logits, new_past|None).

        labels: same shape as input_ids, pad positions must be -100 (ignored
        by the cross-entropy).
        attention_mask: (B, past_len + L), True/1 = real token, covering the
        FULL key sequence including anything already in `past` (the same
        convention HF uses). Needed for left-padded generation batches; right-
        padded teacher-forced batches can leave it None.
        """
        h = self.tok(input_ids)
        new_past: list[tuple[torch.Tensor, torch.Tensor]] = []
        for i, block in enumerate(self.blocks):
            p = past[i] if past is not None else None
            h, np_ = block(h, p, attention_mask)
            if use_cache or past is not None:
                new_past.append(np_)
        logits = self.lm_head(self.norm_f(h))
        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        return loss, logits, new_past

    # -- checkpointing (glue) -------------------------------------------------

    def save(self, dir: str | Path):
        dir = Path(dir)
        dir.mkdir(parents=True, exist_ok=True)
        torch.save({"model": self.state_dict(), "config": self.config.to_dict()}, dir / "model.pt")
        (dir / "config.json").write_text(json.dumps(self.config.to_dict(), indent=2))

    @classmethod
    def load(cls, dir: str | Path, device: torch.device | str = "cpu") -> "TransformerLM":
        ckpt = torch.load(Path(dir) / "model.pt", map_location=device, weights_only=True)
        cfg = TransformerConfig.from_dict(ckpt["config"])
        model = cls(cfg).to(device)
        model.load_state_dict(ckpt["model"])
        return model
