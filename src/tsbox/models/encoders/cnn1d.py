"""CNN1D · 串联核宽 7、5、3 的卷积，经过两次池化后对时间维取平均。"""

from torch import nn

from tsbox.layers.encoders import conv1d


class Model(nn.Module):
    def __init__(self, channels, outputs, width=32, dropout=0.1):
        super().__init__()
        w = width
        layers = [
            conv1d(channels, w, 7),
            nn.MaxPool1d(2, ceil_mode=True),
            conv1d(w, 2 * w, 5, group=True),
            nn.MaxPool1d(2, ceil_mode=True),
        ]
        features = 4 * w
        layers.append(conv1d(2 * w, features, group=True))
        self.net = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(features, outputs))

    def forward_features(self, x):
        z = self.net(x.transpose(1, 2))
        return z.mean(-1)

    def forward(self, x):
        return self.head(self.forward_features(x))
