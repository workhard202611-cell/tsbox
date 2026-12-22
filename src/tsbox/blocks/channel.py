"""Channel · 按各变量整段历史的相似度混合通道。"""

from torch import nn
from torch.nn import functional as F


class ChannelAttention(nn.Module):
    """以变量为 token，沿完整历史计算变量间的相似度。"""

    def __init__(self, channels):
        super().__init__()
        self.mix = nn.Linear(channels, channels)

    def forward(self, x):
        q = F.normalize(x.transpose(1, 2), dim=-1)
        weights = (q @ q.transpose(1, 2)).softmax(-1)
        return x + self.mix(x @ weights.transpose(1, 2))
