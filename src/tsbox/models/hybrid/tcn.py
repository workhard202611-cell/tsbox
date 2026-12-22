"""TCN · 串联膨胀率 1、2、4 的因果卷积残差块，读取最后一个位置。"""

from torch import nn

from tsbox.blocks import TCNBlock


class Model(nn.Module):
    def __init__(self, channels, width, horizon, dropout, length):
        super().__init__()
        self.project = nn.Linear(channels, width)
        self.encoder = nn.Sequential(
            *(TCNBlock(width, dilation=2**i, dropout=dropout) for i in range(3))
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(width, horizon))

    def forward(self, x):
        x = self.project(x)
        x = self.encoder(x)
        summary = x[:, -1]
        return self.head(summary)
