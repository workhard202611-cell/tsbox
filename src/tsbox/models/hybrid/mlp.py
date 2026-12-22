"""MLP · 展平全部时间步与通道，经过带 ReLU 和 Dropout 的两层全连接网络。"""

from torch import nn


class Model(nn.Sequential):
    def __init__(self, channels, width, horizon, dropout, length):
        super().__init__(
            nn.Flatten(),
            nn.Linear(length * channels, width),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(width, horizon),
        )
