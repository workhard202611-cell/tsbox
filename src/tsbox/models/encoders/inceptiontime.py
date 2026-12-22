"""InceptionTime · 六个多尺度卷积单元并联核宽 40、20、10 的分支，每三层设残差。"""

from torch import nn

from tsbox.layers.encoders import InceptionStack


class Model(nn.Module):
    def __init__(self, channels, outputs, width=32, dropout=0.1):
        super().__init__()
        w = width
        features = 4 * w
        self.net = nn.Sequential(InceptionStack(channels, w), InceptionStack(4 * w, w))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(features, outputs))

    def forward_features(self, x):
        z = self.net(x.transpose(1, 2))
        return z.mean(-1)

    def forward(self, x):
        return self.head(self.forward_features(x))
