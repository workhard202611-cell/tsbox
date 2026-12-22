"""TCN · 将两层膨胀因果卷积与输入作残差相加。"""

from torch import nn

from .causal_conv import CausalConv
from .spatial_dropout import SpatialDropout


class TCNBlock(nn.Module):
    """两级因果卷积及残差连接，对应 TCNNet_lstm.m 中的单个残差块。"""

    def __init__(self, channels, kernel=3, dilation=1, dropout=0.1):
        super().__init__()
        # 单通道 LayerNorm 会把信号抹平。
        norm = nn.LayerNorm if channels > 1 else nn.Identity
        self.branch = nn.Sequential(
            CausalConv(channels, kernel, dilation),
            norm(channels),
            SpatialDropout(dropout),
            CausalConv(channels, kernel, dilation),
            norm(channels),
            nn.ReLU(),
            SpatialDropout(dropout),
        )

    def forward(self, x):
        return x + self.branch(x)
