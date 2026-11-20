import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .common import CausalConv1d, FrontEnd, Head, RMSNorm, SwiGLU

CHUNK = 64


def delta_rule_recurrent(q, k, v, beta):
    dtype = v.dtype
    with torch.autocast(device_type=q.device.type, enabled=False):
        q, k, v, beta = (t.float() for t in (q, k, v, beta))
        S = q.new_zeros(q.shape[0], q.shape[1], k.shape[-1], v.shape[-1])
        outs = []
        for t in range(q.shape[2]):
            kt = k[:, :, t].unsqueeze(-1)
            err = v[:, :, t].unsqueeze(-2) - kt.transpose(-1, -2) @ S
            S = S + beta[:, :, t, None, None] * kt @ err
            outs.append((q[:, :, t].unsqueeze(-2) @ S).squeeze(-2))
        return torch.stack(outs, dim=2).to(dtype)


def delta_rule_chunkwise(q, k, v, beta, chunk=CHUNK):
    dtype = v.dtype
    with torch.autocast(device_type=q.device.type, enabled=False):
        q, k, v, beta = (t.float() for t in (q, k, v, beta))
        B, H, T, _ = q.shape
        pad = -T % chunk
        if pad:
            q, k, v = (F.pad(t, (0, 0, 0, pad)) for t in (q, k, v))
            beta = F.pad(beta, (0, pad))
        N = (T + pad) // chunk
        q, k, v = (t.reshape(B, H, N, chunk, t.shape[-1]) for t in (q, k, v))
        beta = beta.reshape(B, H, N, chunk, 1)
        kb, vb = beta * k, beta * v
        kt = k.transpose(-1, -2)
        A = -torch.tril(kb @ kt, -1)
        eye = torch.eye(chunk, device=q.device, dtype=q.dtype)
        W, U = torch.linalg.solve_triangular(eye - A, torch.cat([kb, vb], dim=-1), upper=False, unitriangular=True).split(
            [k.shape[-1], v.shape[-1]], dim=-1
        )
        qk = torch.tril(q @ kt)
        S = q.new_zeros(B, H, k.shape[-1], v.shape[-1])
        outs = []
        for n in range(N):
            u = U[:, :, n] - W[:, :, n] @ S
            outs.append(q[:, :, n] @ S + qk[:, :, n] @ u)
            S = S + kt[:, :, n] @ u
        o = torch.stack(outs, dim=2).reshape(B, H, N * chunk, v.shape[-1])
        return o[:, :, :T].to(dtype)


class DeltaNetMixer(nn.Module):
    def __init__(self, d_model, n_heads=4, d_conv=4):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.q_conv = CausalConv1d(d_model, d_conv)
        self.k_conv = CausalConv1d(d_model, d_conv)
        self.v_conv = CausalConv1d(d_model, d_conv)
        self.beta_proj = nn.Linear(d_model, n_heads, bias=False)
        self.norm = RMSNorm(self.d_head)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        H, D = self.n_heads, self.d_head
        q = F.silu(self.q_conv(self.q_proj(x)))
        k = F.silu(self.k_conv(self.k_proj(x)))
        v = F.silu(self.v_conv(self.v_proj(x)))
        q, k, v = (t.reshape(B, T, H, D).transpose(1, 2) for t in (q, k, v))
        q = F.normalize(q.float(), dim=-1)
        k = F.normalize(k.float(), dim=-1)
        beta = torch.sigmoid(self.beta_proj(x).float()).transpose(1, 2)
        o = delta_rule_chunkwise(q, k, v, beta).transpose(1, 2).to(x.dtype)
        return self.o_proj(self.norm(o).reshape(B, T, H * D))

    def flops(self, T):
        d, H, D = self.d_model, self.n_heads, self.d_head
        return (
            3 * 2 * T * d * d
            + 3 * self.q_conv.flops(T)
            + 3 * 5 * T * d
            + 2 * 4 * T * d
            + 2 * T * d * H
            + 5 * T * H
            + 6 * T * H * D * D
            + H * self.norm.flops(T)
            + 2 * T * d * d
        )


class DeltaNetBlock(nn.Module):
    def __init__(self, d_model, n_heads=4, mlp_hidden=768, d_conv=4):
        super().__init__()
        self.d_model = d_model
        self.norm1 = RMSNorm(d_model)
        self.mixer = DeltaNetMixer(d_model, n_heads=n_heads, d_conv=d_conv)
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, mlp_hidden)

    def forward(self, x):
        x = x + self.mixer(self.norm1(x))
        return x + self.mlp(self.norm2(x))

    def flops(self, T):
        return (
            self.norm1.flops(T)
            + self.mixer.flops(T)
            + self.norm2.flops(T)
            + self.mlp.flops(T)
            + 2 * T * self.d_model
        )


class DeltaNet(nn.Module):
    def __init__(self, d_model=256, n_layers=6, n_heads=4, mlp_hidden=768, d_conv=4, checkpoint=False, pos_table=0):
        super().__init__()
        self.checkpoint = checkpoint
        self.front = FrontEnd(d_model, pos_table)
        self.blocks = nn.ModuleList(
            DeltaNetBlock(d_model, n_heads=n_heads, mlp_hidden=mlp_hidden, d_conv=d_conv) for _ in range(n_layers)
        )
        self.head = Head(d_model)

    def forward(self, b, q, pos, length):
        x = self.front(b, q, pos, length)
        for blk in self.blocks:
            if self.checkpoint and self.training:
                x = checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        return self.head(x)

    def flops(self, T):
        return self.front.flops(T) + sum(blk.flops(T) for blk in self.blocks) + self.head.flops(T)
