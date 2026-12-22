"""VSN · TFT 的逐变量特征变换和权重选择。"""

from torch import nn


class VariableSelection(nn.Module):
    """TFT 中的逐变量变换、选择及重新投影。"""

    def __init__(self, channels, hidden=16):
        super().__init__()
        from tsbox.models.attention.temporalfusiontransformer import VariableSelectionNetwork

        self.embed = nn.Linear(1, hidden)
        self.select = VariableSelectionNetwork(hidden, channels)
        self.out = nn.Linear(hidden, channels)

    def forward(self, x):
        return x + self.out(self.select(self.embed(x.unsqueeze(-1))))
