"""TSA · Crossformer 两阶段注意力，共享路由向量。"""

from math import gcd
from types import SimpleNamespace

from torch import nn
from torch.nn import functional as F

from tsbox.layers.attention import TwoStageAttentionLayer


class TwoStage(nn.Module):
    """Crossformer 两阶段注意力。各时间片共用路由向量以支持变长输入。"""

    def __init__(self, channels, patch=8, hidden=16, heads=4, routers=2, dropout=0.1):
        super().__init__()
        self.patch = patch
        cfg = SimpleNamespace(factor=routers, dropout=dropout)
        self.embed = nn.Linear(patch, hidden)
        self.net = TwoStageAttentionLayer(cfg, 1, routers, hidden, gcd(heads, hidden), dropout=dropout)
        self.restore = nn.Linear(hidden, patch)

    def forward(self, x):
        b, t, c = x.shape
        padded = F.pad(x.transpose(1, 2), (0, -t % self.patch), mode="replicate")
        z = self.embed(padded.reshape(b, c, -1, self.patch))
        z = self.restore(self.net(z)).reshape(b, c, -1)
        return x + z[:, :, :t].transpose(1, 2)
