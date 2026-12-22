"""MovingAvg · 对称滑动平均，边缘复制填充。"""

from torch import nn
from torch.nn import functional as F


class MovingAverage(nn.Module):
    def __init__(self, channels, kernel=5):
        super().__init__()
        if kernel < 1 or kernel % 2 == 0:
            raise ValueError("滑动平均 kernel 需为正奇数。")
        self.kernel = kernel

    def forward(self, x):
        radius = self.kernel // 2
        padded = F.pad(x.transpose(1, 2), (radius, radius), mode="replicate")
        return F.avg_pool1d(padded, self.kernel, 1).transpose(1, 2)
