"""SpatialDropout · 整段历史共用通道掩码，在训练时随机丢弃通道。"""

from torch import nn


class SpatialDropout(nn.Dropout1d):
    """同一样本的整个通道共享丢弃掩码。"""

    def __init__(self, channels, dropout=0.1):
        super().__init__(p=dropout)

    def forward(self, x):
        return super().forward(x.transpose(1, 2)).transpose(1, 2)
