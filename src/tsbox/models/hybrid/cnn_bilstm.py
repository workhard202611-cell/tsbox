"""CNN-BiLSTM · 一维卷积和最大池化后，用 双向 LSTM 编码，拼接两端的隐状态。"""

import torch
from torch import nn


class Model(nn.Module):
    def __init__(self, channels, width, horizon, dropout, length):
        super().__init__()
        self.project = nn.Linear(channels, width)
        self.encoder = nn.Sequential(
            nn.Conv1d(width, width, 3, padding=1), nn.ReLU(), nn.MaxPool1d(2, ceil_mode=True)
        )
        self.rnn = nn.LSTM(width, width // 2, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(width, horizon))

    def forward(self, x):
        x = self.project(x)
        x = self.encoder(x.transpose(1, 2))
        x = x.transpose(1, 2)
        _, (h, _) = self.rnn(x)
        summary = torch.cat([h[-2], h[-1]], dim=-1)
        return self.head(summary)
