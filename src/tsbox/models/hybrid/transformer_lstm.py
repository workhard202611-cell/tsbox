"""Transformer-LSTM · 位置编码和四头注意力编码后，用 LSTM 编码，读取最后一个位置。"""

from torch import nn

from tsbox.layers.embedding import PositionalEmbedding


class Model(nn.Module):
    def __init__(self, channels, width, horizon, dropout, length):
        super().__init__()
        self.project = nn.Linear(channels, width)
        self.position = PositionalEmbedding(width)
        self.encoder = nn.TransformerEncoderLayer(
            width, 4, 2 * width, dropout, activation="gelu", batch_first=True
        )
        self.rnn = nn.LSTM(width, width, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(width, horizon))

    def forward(self, x):
        x = self.project(x)
        x = self.encoder(x + self.position(x))
        x, _ = self.rnn(x)
        summary = x[:, -1]
        return self.head(summary)
