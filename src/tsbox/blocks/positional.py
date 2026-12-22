"""Positional · 正弦与余弦位置编码。"""

from torch import nn

from tsbox.layers.embedding import PositionalEmbedding


class Positional(nn.Module):
    def __init__(self, channels, max_len=5000):
        super().__init__()
        self.embed = PositionalEmbedding(channels + channels % 2, max_len=max_len)

    def forward(self, x):
        return x + self.embed(x)[:, :, : x.size(-1)]
