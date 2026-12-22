"""Interpretable · TFT 的共享值投影和跨头平均。"""

from math import gcd

from torch import nn
from torch.nn import functional as F


class InterpretableAttention(nn.Module):
    """TFT 的共享值投影和跨头平均。"""

    def __init__(self, channels, heads=4, dropout=0.1):
        super().__init__()
        self.heads = gcd(channels, heads)
        self.dim = channels // self.heads
        self.qkv = nn.Linear(channels, channels * 2 + self.dim, bias=False)
        self.out = nn.Sequential(nn.Linear(self.dim, channels, bias=False), nn.Dropout(dropout))

    def forward(self, x):
        batch, length, channels = x.shape
        q, k, v = self.qkv(x).split((channels, channels, self.dim), dim=-1)
        q = q.reshape(batch, length, self.heads, self.dim).transpose(1, 2)
        k = k.reshape(batch, length, self.heads, self.dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v[:, None], is_causal=True)
        return x + self.out(y.mean(1))
