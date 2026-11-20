import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .common import CausalConv1d, FrontEnd, Head, RMSNorm

CHUNK = 64
SCAN_FLOPS_PER_STATE = 10


def _scan_chunk(x, delta, A, B, C, h0):
    a = torch.exp(delta.unsqueeze(-1) * A)
    b = (delta * x).unsqueeze(-1) * B.unsqueeze(2)
    b = torch.cat([(a[:, :1] * h0.unsqueeze(1) + b[:, :1]), b[:, 1:]], dim=1)
    L = x.shape[1]
    k = 1
    while k < L:
        b_new = torch.cat([b[:, :k], a[:, k:] * b[:, :-k] + b[:, k:]], dim=1)
        if 2 * k < L:
            a = torch.cat([a[:, :k], a[:, k:] * a[:, :-k]], dim=1)
        b = b_new
        k *= 2
    y = (b * C.unsqueeze(2)).sum(-1)
    return y, b[:, -1]


_compiled = {}


def _chunk_fn(compile_scan):
    if not compile_scan:
        return _scan_chunk
    if "fn" not in _compiled:
        _compiled["fn"] = torch.compile(_scan_chunk)
    return _compiled["fn"]


def selective_scan(x, delta, A, B, C, chunk=CHUNK, checkpoint_chunks=False, compile_scan=False):
    dtype = x.dtype
    fn = _chunk_fn(compile_scan and x.is_cuda)
    with torch.autocast(device_type=x.device.type, enabled=False):
        x, delta, A, B, C = (t.float() for t in (x, delta, A, B, C))
        h = x.new_zeros(x.shape[0], x.shape[2], A.shape[1])
        ys = []
        for s in range(0, x.shape[1], chunk):
            args = (x[:, s : s + chunk], delta[:, s : s + chunk], A, B[:, s : s + chunk], C[:, s : s + chunk], h)
            if checkpoint_chunks:
                y, h = checkpoint(fn, *args, use_reentrant=False)
            else:
                y, h = fn(*args)
            ys.append(y)
        return torch.cat(ys, dim=1).to(dtype)


def selective_scan_ref(x, delta, A, B, C):
    dtype = x.dtype
    with torch.autocast(device_type=x.device.type, enabled=False):
        x, delta, A, B, C = (t.float() for t in (x, delta, A, B, C))
        h = x.new_zeros(x.shape[0], x.shape[2], A.shape[1])
        ys = []
        for t in range(x.shape[1]):
            a = torch.exp(delta[:, t].unsqueeze(-1) * A)
            b = (delta[:, t] * x[:, t]).unsqueeze(-1) * B[:, t].unsqueeze(1)
            h = a * h + b
            ys.append((h * C[:, t].unsqueeze(1)).sum(-1))
        return torch.stack(ys, dim=1).to(dtype)


class MambaMixer(nn.Module):
    def __init__(self, d_model, d_state=16, expand=2, d_conv=4, dt_rank=None, checkpoint_chunks=False, compile_scan=False):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = expand * d_model
        self.d_conv = d_conv
        self.dt_rank = dt_rank or math.ceil(d_model / 16)
        self.checkpoint_chunks = checkpoint_chunks
        self.compile_scan = compile_scan
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)
        self.conv = CausalConv1d(self.d_inner, d_conv)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self._init_dt()

    def _init_dt(self):
        bound = self.dt_rank**-0.5
        nn.init.uniform_(self.dt_proj.weight, -bound, bound)
        lo, hi = math.log(1e-3), math.log(1e-1)
        dt = torch.exp(torch.rand(self.d_inner) * (hi - lo) + lo)
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))

    def forward(self, x):
        x, z = self.in_proj(x).chunk(2, dim=-1)
        x = F.silu(self.conv(x))
        dt, B, C = self.x_proj(x).split([self.dt_rank, self.d_state, self.d_state], dim=-1)
        delta = F.softplus(self.dt_proj(dt).float())
        A = -torch.exp(self.A_log.float())
        y = selective_scan(x, delta, A, B, C, checkpoint_chunks=self.checkpoint_chunks and self.training, compile_scan=self.compile_scan)
        y = y + self.D * x
        return self.out_proj(y * F.silu(z))

    def flops(self, T):
        di, d, n = self.d_inner, self.d_model, self.d_state
        return (
            2 * T * d * 2 * di
            + self.conv.flops(T)
            + 5 * T * di
            + 2 * T * di * (self.dt_rank + 2 * n)
            + 2 * T * self.dt_rank * di
            + 5 * T * di
            + SCAN_FLOPS_PER_STATE * T * di * n
            + 2 * T * di
            + 6 * T * di
            + 2 * T * di * d
        )


class MambaBlock(nn.Module):
    def __init__(self, d_model, **mixer_kwargs):
        super().__init__()
        self.d_model = d_model
        self.norm = RMSNorm(d_model)
        self.mixer = MambaMixer(d_model, **mixer_kwargs)

    def forward(self, x):
        return x + self.mixer(self.norm(x))

    def flops(self, T):
        return self.norm.flops(T) + self.mixer.flops(T) + T * self.d_model


class Mamba(nn.Module):
    def __init__(
        self,
        d_model=256,
        n_layers=12,
        d_state=16,
        expand=2,
        d_conv=4,
        dt_rank=None,
        checkpoint=False,
        checkpoint_chunks=False,
        compile_scan=False,
        pos_table=0,
    ):
        super().__init__()
        self.checkpoint = checkpoint
        self.front = FrontEnd(d_model, pos_table)
        self.blocks = nn.ModuleList(
            MambaBlock(
                d_model,
                d_state=d_state,
                expand=expand,
                d_conv=d_conv,
                dt_rank=dt_rank,
                checkpoint_chunks=checkpoint_chunks,
                compile_scan=compile_scan,
            )
            for _ in range(n_layers)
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
