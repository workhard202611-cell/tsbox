"""Temporal · 根据各时间点的内容学习权重。"""

from torch import nn


class TemporalAttention(nn.Module):
    """每个时间点一个权重，均匀权重时保留原幅值。"""

    def __init__(self, channels, hidden=16):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(channels, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, x):
        return x * (self.score(x).softmax(1) * x.size(1))
