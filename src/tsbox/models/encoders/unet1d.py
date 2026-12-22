"""UNet1D · 三次下采样和带跳跃连接的上采样，插值对齐奇数长度的窗口。"""

from torch import nn

from tsbox.layers.encoders import UNet


class Model(nn.Module):
    def __init__(self, channels, outputs, width=32, dropout=0.1):
        super().__init__()
        w = width
        features = w
        self.net = UNet(channels, w)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(features, outputs))

    def forward_features(self, x):
        z = self.net(x.transpose(1, 2))
        return z.mean(-1)

    def forward(self, x):
        return self.head(self.forward_features(x))
