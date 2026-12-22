"""CNN-LSTM-SE-Att · 一维卷积和最大池化后，先用 SE 调整通道权重，再用 LSTM 编码，以多头自注意力和时间均值汇总序列。"""

from torch import nn

from tsbox.blocks import MHA, SE


class Model(nn.Module):
    def __init__(self, channels, width, horizon, dropout, length):
        super().__init__()
        self.project = nn.Linear(channels, width)
        self.encoder = nn.Sequential(
            nn.Conv1d(width, width, 3, padding=1), nn.ReLU(), nn.MaxPool1d(2, ceil_mode=True)
        )
        self.se = SE(width)
        self.rnn = nn.LSTM(width, width, batch_first=True)
        self.attention = MHA(width, dropout=dropout)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(width, horizon))

    def forward(self, x):
        x = self.project(x)
        x = self.encoder(x.transpose(1, 2))
        x = x.transpose(1, 2)
        x = self.se(x)
        x, _ = self.rnn(x)
        summary = self.attention(x).mean(1)
        return self.head(summary)
