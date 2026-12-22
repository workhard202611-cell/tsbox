"""Haar · 一级 Haar 细节软阈值去噪。"""

import torch
from torch import nn
from torch.nn import functional as F


class Haar(nn.Module):
    """一级 Haar 小波软阈值去噪，奇数长度末端补一个观测再裁回。"""

    def __init__(self, channels, threshold=0.15):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        z = torch.cat([x, x[:, -1:]], 1) if x.size(1) % 2 else x
        even, odd = z[:, ::2], z[:, 1::2]
        low = (even + odd) / 2
        high = F.softshrink((even - odd) / 2, lambd=self.threshold / 2**0.5)
        return torch.stack((low + high, low - high), dim=2).flatten(1, 2)[:, : x.size(1)]
