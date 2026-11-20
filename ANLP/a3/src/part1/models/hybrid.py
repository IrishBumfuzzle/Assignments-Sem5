from torch import nn
from torch.utils.checkpoint import checkpoint

from .common import FrontEnd, Head
from .deltanet import DeltaNetBlock
from .mamba import MambaBlock


class Hybrid(nn.Module):
    def __init__(
        self,
        d_model=256,
        n_stages=3,
        n_mamba=2,
        n_heads=4,
        mlp_hidden=768,
        d_conv=4,
        checkpoint=False,
        pos_table=0,
        **mamba_kwargs,
    ):
        super().__init__()
        self.checkpoint = checkpoint
        self.front = FrontEnd(d_model, pos_table)
        blocks = []
        for _ in range(n_stages):
            blocks.extend(MambaBlock(d_model, d_conv=d_conv, **mamba_kwargs) for _ in range(n_mamba))
            blocks.append(DeltaNetBlock(d_model, n_heads=n_heads, mlp_hidden=mlp_hidden, d_conv=d_conv))
        self.blocks = nn.ModuleList(blocks)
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
