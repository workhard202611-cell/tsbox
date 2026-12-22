"""SE · 对时间维求均值，用门控网络重新分配通道权重。"""

from torch import nn


class SE(nn.Module):
    """时间全局池化后计算通道门控。"""

    def __init__(self, channels, reduction=4):
        super().__init__()
        mid = max(1, channels // reduction)
        self.gate = nn.Sequential(
            nn.Linear(channels, mid), nn.SiLU(), nn.Linear(mid, channels), nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.gate(x.mean(1, keepdim=True))
