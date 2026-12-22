"""AutoCorr · Autoformer 的延迟相关聚合。"""

from math import gcd

from torch import nn

from tsbox.layers.auto_correlation import AutoCorrelation, AutoCorrelationLayer


class AutoCorr(nn.Module):
    def __init__(self, channels, heads=4, factor=1):
        super().__init__()
        self.attn = AutoCorrelationLayer(AutoCorrelation(False, factor), channels, gcd(channels, heads))

    def forward(self, x):
        return x + self.attn(x, x, x, None)[0]
