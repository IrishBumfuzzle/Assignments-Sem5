import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .common import FrontEnd, Head, RMSNorm, SwiGLU


def rope(x, pos, base=10000.0):
    half = x.shape[-1] // 2
    inv = torch.pow(base, -torch.arange(half, device=x.device).float() / half)
    angle = pos.float().unsqueeze(-1) * inv
    cos = torch.cos(angle).unsqueeze(1)
    sin = torch.sin(angle).unsqueeze(1)
    x1, x2 = x[..., :half].float(), x[..., half:].float()
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).to(x.dtype)


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, q_chunk):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_h = d_model // n_heads
        self.q_chunk = q_chunk
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)

    def _attend(self, q, k, v, start):
        n_q, n_k = q.shape[2], k.shape[2]
        scores = torch.matmul(q, k.transpose(-1, -2)) / self.d_h**0.5
        qi = torch.arange(start, start + n_q, device=q.device).unsqueeze(1)
        kj = torch.arange(n_k, device=q.device).unsqueeze(0)
        scores = scores.masked_fill(kj > qi, float("-inf"))
        attn = torch.softmax(scores.float(), dim=-1).to(v.dtype)
        return torch.matmul(attn, v)

    def forward(self, x, pos):
        B, T, _ = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.d_h)
        q, k, v = (qkv[:, :, i].transpose(1, 2) for i in range(3))
        q = rope(q, pos)
        k = rope(k, pos)
        if T > 2 * self.q_chunk:
            outs = []
            for s in range(0, T, self.q_chunk):
                e = min(s + self.q_chunk, T)
                outs.append(self._attend(q[:, :, s:e], k[:, :, :e], v[:, :, :e], s))
            o = torch.cat(outs, dim=2)
        else:
            o = self._attend(q, k, v, 0)
        return self.out(o.transpose(1, 2).reshape(B, T, self.d_model))

    def flops(self, T):
        proj = 2 * T * self.d_model * 4 * self.d_model
        attn = 2 * T * (T + 1) * self.d_model
        softmax = 5 * self.n_heads * T * (T + 1) // 2
        rot = 6 * T * 2 * self.d_model
        return proj + attn + softmax + rot


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, mlp_hidden, q_chunk):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, q_chunk)
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, mlp_hidden)
        self.d_model = d_model

    def forward(self, x, pos):
        x = x + self.attn(self.norm1(x), pos)
        return x + self.mlp(self.norm2(x))

    def flops(self, T):
        return (
            self.norm1.flops(T)
            + self.attn.flops(T)
            + self.norm2.flops(T)
            + self.mlp.flops(T)
            + 2 * T * self.d_model
        )


class Transformer(nn.Module):
    def __init__(self, d_model=256, n_layers=6, n_heads=8, mlp_hidden=768, q_chunk=1024, checkpoint=False, pos_table=0):
        super().__init__()
        self.checkpoint = checkpoint
        self.front = FrontEnd(d_model, pos_table)
        self.blocks = nn.ModuleList(
            TransformerBlock(d_model, n_heads, mlp_hidden, q_chunk) for _ in range(n_layers)
        )
        self.head = Head(d_model)

    def forward(self, b, q, pos, length):
        x = self.front(b, q, pos, length)
        for blk in self.blocks:
            if self.checkpoint and self.training:
                x = checkpoint(blk, x, pos, use_reentrant=False)
            else:
                x = blk(x, pos)
        return self.head(x)

    def flops(self, T):
        return self.front.flops(T) + sum(blk.flops(T) for blk in self.blocks) + self.head.flops(T)
