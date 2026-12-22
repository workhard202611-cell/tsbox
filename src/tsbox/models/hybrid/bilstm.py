"""BiLSTM · 双向读取已知窗口，拼接前向与反向的最终隐状态。"""

import torch
from torch import nn


class Model(nn.Module):
    def __init__(self, channels, width, horizon, dropout, length):
        super().__init__()
        self.project = nn.Linear(channels, width)
        self.rnn = nn.LSTM(width, width // 2, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(width, horizon))

    def forward(self, x):
        x = self.project(x)
        _, (h, _) = self.rnn(x)
        summary = torch.cat([h[-2], h[-1]], dim=-1)
        return self.head(summary)
