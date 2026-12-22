"""ResidualAttention · 将上一层的注意力分数加到下一层的归一化前分数。"""

import torch
from torch import nn


class _ScoreLayer(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Sequential(nn.Linear(width, width), nn.Dropout(dropout))
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.ff = nn.Sequential(
            nn.Linear(width, 2 * width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * width, width),
            nn.Dropout(dropout),
        )

    def forward(self, x, previous):
        b, length, width = x.shape
        q, k, v = self.qkv(x).view(b, length, 3, self.heads, width // self.heads).permute(2, 0, 3, 1, 4)
        scores = (q @ k.transpose(-1, -2)) * q.size(-1) ** -0.5
        if previous is not None:
            scores = scores + previous
        context = (scores.softmax(-1) @ v).transpose(1, 2).reshape(b, length, width)
        x = self.norm1(x + self.proj(context))
        return self.norm2(x + self.ff(x)), scores


class ResidualAttention(nn.Module):
    """TST 的跨层注意力。前一层的分数在 softmax 之前相加。"""

    def __init__(
        self, channels, width=16, heads=4, depth=3, dropout=0.1, max_len=2048, *, project_back=True
    ):
        super().__init__()
        if min(width, heads, depth, max_len) < 1 or width % heads:
            raise ValueError("宽度与层数须为正，width 应为 heads 的整数倍。")
        self.pos = nn.Parameter(torch.empty(1, max_len, width).uniform_(-0.02, 0.02))
        self.input = nn.Linear(channels, width)
        self.drop = nn.Dropout(dropout)
        self.layers = nn.ModuleList(_ScoreLayer(width, heads, dropout) for _ in range(depth))
        self.output = nn.Linear(width, channels) if project_back else None

    def forward(self, x):
        if x.size(1) > self.pos.size(1):
            raise ValueError(f"TST 窗口长度超过 {self.pos.size(1)}。")
        z = self.drop(self.input(x) + self.pos[:, : x.size(1)])
        scores = None
        for layer in self.layers:
            z, scores = layer(z, scores)
        return z if self.output is None else x + self.output(z)
