"""CNN1D-LSTM · 以卷积和池化缩短序列，读出 LSTM 的最终隐状态。"""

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
        features = 2 * w
        self.lstm = nn.LSTM(2 * w, features, batch_first=True)
        self.net = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(features, outputs))

    def forward_features(self, x):
        z = self.net(x.transpose(1, 2))
        return self.lstm(z.transpose(1, 2))[1][0][-1]

    def forward(self, x):
        return self.head(self.forward_features(x))
