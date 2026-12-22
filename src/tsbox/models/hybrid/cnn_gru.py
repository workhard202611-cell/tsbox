"""CNN-GRU · 一维卷积和最大池化后，用 GRU 编码，读取最后一个位置。"""

from torch import nn


class Model(nn.Module):
    def __init__(self, channels, width, horizon, dropout, length):
        super().__init__()
        self.project = nn.Linear(channels, width)
        self.encoder = nn.Sequential(
            nn.Conv1d(width, width, 3, padding=1), nn.ReLU(), nn.MaxPool1d(2, ceil_mode=True)
        )
        self.rnn = nn.GRU(width, width, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(width, horizon))

    def forward(self, x):
        x = self.project(x)
        x = self.encoder(x.transpose(1, 2))
        x = x.transpose(1, 2)
        x, _ = self.rnn(x)
        summary = x[:, -1]
        return self.head(summary)
