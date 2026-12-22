"""DSAttention · 用窗口波动和内容学习去平稳化注意力因子。"""

from math import gcd

from torch import nn

from tsbox.layers.attention import AttentionLayer, DSAttention


class DeStationary(nn.Module):
    """用窗口波动率和各时刻内容学习温度与偏置。"""

    def __init__(self, channels, heads=4, dropout=0.1):
        super().__init__()
        self.tau = nn.Sequential(nn.Linear(channels, 1), nn.Softplus())
        self.delta = nn.Linear(channels, 1)
        self.attn = AttentionLayer(
            DSAttention(False, attention_dropout=dropout), channels, gcd(channels, heads)
        )

    def forward(self, x):
        scale = (x.var(1, unbiased=False) + 1e-5).sqrt()
        q = (x - x.mean(1, keepdim=True)) / scale[:, None]
        return x + self.attn(q, q, q, None, self.tau(scale), self.delta(x).squeeze(-1))[0]
