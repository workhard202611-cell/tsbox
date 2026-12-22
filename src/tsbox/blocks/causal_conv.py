"""CausalConv · 只在左侧补齐的因果卷积。"""

from torch import nn
from torch.nn import functional as F


class CausalConv(nn.Module):
    def __init__(self, channels, kernel=3, dilation=1):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(channels, channels, kernel, dilation=dilation)

    def forward(self, x):
        return self.conv(F.pad(x.transpose(1, 2), (self.pad, 0))).transpose(1, 2)
