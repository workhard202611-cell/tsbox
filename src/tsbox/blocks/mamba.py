"""Mamba · MambaSimple 状态空间残差块。"""

from torch import nn


class Mamba(nn.Module):
    def __init__(self, channels, state_size=8):
        super().__init__()
        from types import SimpleNamespace

        from tsbox.models.dynamics.mambasimple import ResidualBlock

        cfg = SimpleNamespace(d_model=channels, d_ff=state_size, d_conv=4)
        self.net = ResidualBlock(cfg, 2 * channels, (channels + 15) // 16)

    def forward(self, x):
        return self.net(x)
