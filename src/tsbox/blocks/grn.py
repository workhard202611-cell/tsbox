"""GRN · 用门控控制残差分支的输出，并归一化各通道。"""

from torch import nn


class GRN(nn.Module):
    """TFT 门控残差网络。内部扩维使单通道也能使用归一化。"""

    def __init__(self, channels, dropout=0.1):
        super().__init__()
        from tsbox.models.attention.temporalfusiontransformer import GRN as TFTGate

        hidden = max(channels, 8)
        self.net = nn.Sequential(
            nn.Linear(channels, hidden),
            TFTGate(hidden, hidden, dropout=dropout),
            nn.Linear(hidden, channels),
        )

    def forward(self, x):
        return x + self.net(x)
