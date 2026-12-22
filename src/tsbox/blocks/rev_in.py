"""RevIN · 可逆的逐窗口标准化。"""

from torch import nn


class RevIN(nn.Module):
    """可逆实例归一化。由调用者显式保留每个窗口的统计量，避免多次前向互相覆盖。"""

    def __init__(self, channels, eps=1e-5):
        super().__init__()
        self.eps = eps

    def normalize(self, x):
        mean = x.mean(1, keepdim=True).detach()
        scale = (x.var(1, unbiased=False, keepdim=True) + self.eps).sqrt().detach()
        return (x - mean) / scale, (mean, scale)

    def forward(self, x):
        return self.normalize(x)[0]

    @staticmethod
    def restore(y, stats):
        mean, scale = stats
        if y.ndim == 2:
            mean, scale = mean[..., -1], scale[..., -1]
        return y * scale + mean
