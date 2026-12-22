"""GLU · 用一条线性投影的 sigmoid 值门控另一条投影。"""

from torch import nn
from torch.nn import functional as F


class GLU(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.projection = nn.Linear(channels, 2 * channels)

    def forward(self, x):
        return F.glu(self.projection(x), dim=-1)
