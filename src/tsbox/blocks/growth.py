"""Growth · ETSformer 的增长层。"""

from math import gcd

from torch import nn


class Growth(nn.Module):
    """ETSformer 增长层，对一阶变化做多头指数平滑。"""

    def __init__(self, channels, heads=4, dropout=0.1):
        super().__init__()
        from tsbox.layers.etsformer import GrowthLayer

        self.net = GrowthLayer(channels, gcd(channels, heads), dropout=dropout)

    def forward(self, x):
        return x + self.net(x)[:, 1:]
