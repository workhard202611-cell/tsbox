"""TCN-BiLSTM · 三级膨胀因果卷积后，用 双向 LSTM 编码，拼接两端的隐状态。"""

import torch
from torch import nn

from tsbox.blocks import TCNBlock


class Model(nn.Module):
    def __init__(self, channels, width, horizon, dropout, length):
        super().__init__()
        self.project = nn.Linear(channels, width)
        self.encoder = nn.Sequential(
            *(TCNBlock(width, dilation=2**i, dropout=dropout) for i in range(3))
        )
        self.rnn = nn.LSTM(width, width // 2, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(width, horizon))

    def forward(self, x):
        x = self.project(x)
        x = self.encoder(x)
        _, (h, _) = self.rnn(x)
        summary = torch.cat([h[-2], h[-1]], dim=-1)
        return self.head(summary)
