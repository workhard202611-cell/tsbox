"""TST · 使用可学习的位置向量，在三层注意力之间累积归一化前的分数。"""

# TSCIL-inspired model with a shared forecast/classification head.
# See licenses/TSCIL.txt (Apache-2.0).
from torch import nn

from tsbox.blocks import ResidualAttention


class Model(nn.Module):
    def __init__(self, channels, outputs, width=32, dropout=0.1):
        super().__init__()
        w = width
        features = w
        self.net = ResidualAttention(channels, w, dropout=dropout, project_back=False)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(features, outputs))

    def forward_features(self, x):
        return self.net(x).mean(1)

    def forward(self, x):
        return self.head(self.forward_features(x))
