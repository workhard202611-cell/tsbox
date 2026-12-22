"""CNN-iTransformer-LSTM · 卷积池化后以特征图为注意力单元，恢复时间轴再送入 LSTM。"""

from torch import nn


class Model(nn.Module):
    def __init__(self, channels, width, horizon, dropout, length):
        super().__init__()
        self.project = nn.Linear(channels, width)
        self.encoder = nn.Sequential(
            nn.Conv1d(width, width, 3, padding=1), nn.ReLU(), nn.MaxPool1d(2, ceil_mode=True)
        )
        # 每张卷积特征图作为一个 token，沿特征图做注意力，再还原时间轴。
        pooled = (length + 1) // 2
        self.inverted = nn.Sequential(
            nn.Linear(pooled, width),
            nn.TransformerEncoderLayer(
                width, 4, 2 * width, dropout, activation="gelu", batch_first=True
            ),
            nn.Linear(width, pooled),
        )
        self.rnn = nn.LSTM(width, width, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(width, horizon))

    def forward(self, x):
        x = self.project(x)
        x = self.encoder(x.transpose(1, 2))
        x = x + self.inverted(x)
        x = x.transpose(1, 2)
        x, _ = self.rnn(x)
        summary = x[:, -1]
        return self.head(summary)
