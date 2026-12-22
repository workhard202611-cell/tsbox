"""NLM · 根据局部片段的相似性对周围观测加权。"""

from torch import nn
from torch.nn import functional as F


class NLM(nn.Module):
    """非局部均值。以局部小片的距离加权相邻观测，边缘采用复制填充。"""

    def __init__(self, channels, radius=4, patch=3, sigma=0.5):
        super().__init__()
        if patch < 1 or patch % 2 == 0 or radius < 0 or sigma <= 0:
            raise ValueError("patch 需为正奇数，radius 非负，sigma 为正。")
        self.radius, self.patch, self.sigma = radius, patch, sigma

    def forward(self, x):
        r, k = self.radius, self.patch
        padded = F.pad(x.transpose(1, 2), (r + k // 2,) * 2, mode="replicate")
        windows = padded.unfold(-1, k, 1).unfold(2, 2 * r + 1, 1)
        distances = (windows - windows[..., r : r + 1]).square().mean(-2)
        weight = (-distances / (2 * self.sigma**2)).softmax(-1)
        return (windows[..., k // 2, :] * weight).sum(-1).transpose(1, 2)
