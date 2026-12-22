"""SCI · SCINet 奇偶分支交互，自动处理奇数长度。"""

import torch
from torch import nn


class SCI(nn.Module):
    """SCINet 的奇偶分支交互，自动补齐末端。"""

    def __init__(self, channels):
        super().__init__()
        from tsbox.models.sequence.scinet import SCIBlock

        self.net = SCIBlock(channels)

    def forward(self, x):
        padded = torch.cat([x, x[:, -1:]], dim=1) if x.size(1) % 2 else x
        even, odd = self.net(padded)
        return torch.stack([even, odd], dim=2).flatten(1, 2)[:, : x.size(1)]
