"""Fourier · FEDformer 的可学习低频变换。"""

from math import gcd

from torch import nn


class Fourier(nn.Module):
    """FEDformer 的可学习复数频域变换，保留低频。"""

    def __init__(self, channels, modes=8, heads=4):
        super().__init__()
        from tsbox.layers.fourier import FourierBlock

        self.heads = gcd(channels, heads)
        self.net = FourierBlock(channels, channels, self.heads, 2 * modes, modes, "low")

    def forward(self, x):
        z = x.reshape(*x.shape[:2], self.heads, -1)
        return x + self.net(z, z, z, None)[0].reshape_as(x)
