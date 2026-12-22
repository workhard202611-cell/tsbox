"""Inception · 多个卷积核并行提取时间模式。"""

import torch
from torch import nn
from torch.nn import functional as F


class Inception(nn.Module):
    """沿时间轴提取多个尺度的局部变化。"""

    def __init__(self, channels, kernels=(1, 3, 5, 7)):
        super().__init__()
        self.branches = nn.ModuleList(nn.Conv1d(channels, channels, k, padding="same") for k in kernels)

    def forward(self, x):
        y = torch.stack([branch(x.transpose(1, 2)) for branch in self.branches]).mean(0)
        return F.gelu(y.transpose(1, 2)) + x
