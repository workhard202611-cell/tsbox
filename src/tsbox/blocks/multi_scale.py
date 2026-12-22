"""MultiScale · 自适应混合多窗口趋势和季节残差。"""

import torch
from torch import nn

from .moving_avg import MovingAverage


class MultiScale(nn.Module):
    """学习不同窗口的趋势权重，再与季节残差融合。"""

    def __init__(self, channels, kernels=(3, 7, 15)):
        super().__init__()
        self.smoothers = nn.ModuleList(MovingAverage(channels, k) for k in kernels)
        self.weight = nn.Linear(1, len(kernels))
        self.fuse = nn.Linear(channels * 2, channels)

    def forward(self, x):
        trends = torch.stack([layer(x) for layer in self.smoothers], dim=-1)
        trend = (trends * self.weight(x.unsqueeze(-1)).softmax(-1)).sum(-1)
        return x + self.fuse(torch.cat((trend, x - trend), dim=-1))
