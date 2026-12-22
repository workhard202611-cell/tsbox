"""ResNet1D · 用三个残差单元堆叠核宽 7、5、3 的卷积，再全局平均池化。"""

from torch import nn

from tsbox.layers.encoders import ResidualUnit


class Model(nn.Module):
    def __init__(self, channels, outputs, width=32, dropout=0.1):
        super().__init__()
        w = width
        features = 2 * w
        self.net = nn.Sequential(
            ResidualUnit(channels, w), ResidualUnit(w, 2 * w), ResidualUnit(2 * w, 2 * w)
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(features, outputs))

    def forward_features(self, x):
        z = self.net(x.transpose(1, 2))
        return z.mean(-1)

    def forward(self, x):
        return self.head(self.forward_features(x))
