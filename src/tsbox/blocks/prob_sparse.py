"""ProbSparse · Informer 的稀疏查询。"""

from math import gcd

import torch
from torch import nn

from tsbox.layers.attention import AttentionLayer, ProbAttention


class ProbSparse(nn.Module):
    """Informer 的稀疏查询注意力，评估时固定抽样。"""

    def __init__(self, channels, heads=4, factor=1):
        super().__init__()
        self.attn = AttentionLayer(ProbAttention(False, factor), channels, gcd(channels, heads))

    def forward(self, x):
        if self.training:
            y = self.attn(x, x, x, None)[0]
        else:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(2026)
                y = self.attn(x, x, x, None)[0]
        return x + y
