"""MHA · 多头时间自注意力与残差。"""

from math import gcd

import torch
from torch import nn


class MHA(nn.Module):
    def __init__(self, channels, heads=4, dropout=0.1, causal=False):
        super().__init__()
        self.causal = causal
        self.attn = nn.MultiheadAttention(
            channels, gcd(channels, heads), dropout=dropout, batch_first=True
        )

    def forward(self, x):
        mask = None
        if self.causal:
            mask = torch.ones(x.size(1), x.size(1), device=x.device, dtype=torch.bool).triu(1)
        y, _ = self.attn(x, x, x, attn_mask=mask, need_weights=False)
        return x + y
