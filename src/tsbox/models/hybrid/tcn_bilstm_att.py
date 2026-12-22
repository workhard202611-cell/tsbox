"""TCN-BiLSTM-Att · 三级膨胀因果卷积后，用 双向 LSTM 编码，以多头自注意力和时间均值汇总序列。"""

from torch import nn

from tsbox.blocks import MHA, TCNBlock


class Model(nn.Module):
    def __init__(self, channels, width, horizon, dropout, length):
        super().__init__()
        self.project = nn.Linear(channels, width)
        self.encoder = nn.Sequential(
            *(TCNBlock(width, dilation=2**i, dropout=dropout) for i in range(3))
        )
        self.rnn = nn.LSTM(width, width // 2, batch_first=True, bidirectional=True)
        self.attention = MHA(width, dropout=dropout)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(width, horizon))

    def forward(self, x):
        x = self.project(x)
        x = self.encoder(x)
        x, _ = self.rnn(x)
        summary = self.attention(x).mean(1)
        return self.head(summary)
