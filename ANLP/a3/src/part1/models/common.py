import torch
import torch.nn.functional as F
from torch import nn

N_CLASSES = 27
BASE_VOCAB = 64
FILLER_VOCAB = 19
MAX_LEN_EMB = 512


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.d = d
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return xf.to(x.dtype) * self.weight

    def flops(self, T):
        return 4 * T * self.d


class SwiGLU(nn.Module):
    def __init__(self, d, hidden):
        super().__init__()
        self.d = d
        self.hidden = hidden
        self.w1 = nn.Linear(d, hidden, bias=False)
        self.w3 = nn.Linear(d, hidden, bias=False)
        self.w2 = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))

    def flops(self, T):
        return 6 * T * self.d * self.hidden + 5 * T * self.hidden


def sinusoidal(positions, d):
    idx = torch.arange(d, device=positions.device)
    freq = torch.pow(10000.0, -(2 * (idx // 2)).float() / d)
    angle = positions.clamp(min=0).float().unsqueeze(-1) * freq
    return torch.where(idx % 2 == 0, torch.sin(angle), torch.cos(angle))


class FrontEnd(nn.Module):
    def __init__(self, d_model, pos_table=0):
        super().__init__()
        self.d_model = d_model
        self.pos_table = pos_table
        self.emb_pos = nn.Embedding(pos_table, d_model) if pos_table else None
        self.emb_b = nn.Embedding(BASE_VOCAB, d_model)
        self.emb_q = nn.Embedding(FILLER_VOCAB, d_model)
        self.emb_len = nn.Embedding(MAX_LEN_EMB + 1, d_model)

    def forward(self, b, q, pos, length):
        rev = length.unsqueeze(1) - 1 - pos
        x = self.emb_b(b) + self.emb_q(q)
        x = x + sinusoidal(pos, self.d_model) + sinusoidal(rev, self.d_model)
        if self.emb_pos is not None:
            x = x + self.emb_pos(pos.clamp(max=self.pos_table - 1))
        return x + self.emb_len(length.clamp(max=MAX_LEN_EMB)).unsqueeze(1)

    def flops(self, T):
        return 5 * T * self.d_model


class Head(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model
        self.norm = RMSNorm(d_model)
        self.proj = nn.Linear(d_model, N_CLASSES)

    def forward(self, x):
        return self.proj(self.norm(x))

    def flops(self, T):
        return self.norm.flops(T) + 2 * T * self.d_model * N_CLASSES


class CausalConv1d(nn.Module):
    def __init__(self, channels, kernel):
        super().__init__()
        self.channels = channels
        self.kernel = kernel
        self.conv = nn.Conv1d(channels, channels, kernel, groups=channels, bias=True)

    def forward(self, x):
        y = F.pad(x.transpose(1, 2), (self.kernel - 1, 0))
        return self.conv(y).transpose(1, 2)

    def flops(self, T):
        return 2 * T * self.channels * self.kernel
