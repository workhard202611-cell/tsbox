"""EMA · 每个通道独立学习指数平滑系数。"""

import torch
from torch import nn


class EMA(nn.Module):
    """逐通道可学习的指数平滑。"""

    def __init__(self, channels, alpha=0.3):
        super().__init__()
        if not 0 < alpha < 1:
            raise ValueError("alpha 需位于 (0, 1)。")
        self.logits = nn.Parameter(torch.logit(torch.full((channels,), float(alpha))))

    def forward(self, x):
        alpha = self.logits.sigmoid()
        values = [x[:, 0]]
        for step in x.unbind(1)[1:]:
            values.append(torch.lerp(values[-1], step, alpha))
        return torch.stack(values, dim=1)
